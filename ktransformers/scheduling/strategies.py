"""Pluggable expert scheduling strategies for HybriMoE."""

from __future__ import annotations

from typing import List, Optional, Set

from ktransformers.scheduling.latency_model import ExpertLatencyModel
from ktransformers.scheduling.types import ScheduleInput, ScheduleOutput


def _token_count(id_counts, expert_id: int) -> int:
    try:
        v = id_counts[expert_id]
        return int(v.item() if hasattr(v, "item") else v)
    except Exception:
        return 1


class ExpertSchedulingStrategy:
    name = "base"

    def __init__(self, latency: Optional[ExpertLatencyModel] = None):
        self.latency = latency or ExpertLatencyModel.default_hybrimoe_fallback()

    def decide(self, inp: ScheduleInput) -> ScheduleOutput:
        raise NotImplementedError


class GPUOnlyStrategy(ExpertSchedulingStrategy):
    name = "gpuonly"

    def decide(self, inp: ScheduleInput) -> ScheduleOutput:
        return ScheduleOutput(
            cpu_experts=[],
            gpu_experts=list(inp.active_experts),
            preload_experts=[],
            org_indexes=None,
            reason="gpu-only",
            strategy=self.name,
        )


class HSSStrategy(ExpertSchedulingStrategy):
    """Original HybriMoE Hybrid Scheduling Strategy (HSS), using latency lookup."""

    name = "hss"

    def decide(self, inp: ScheduleInput) -> ScheduleOutput:
        if inp.phase == "prefill":
            return ScheduleOutput(
                cpu_experts=[],
                gpu_experts=list(inp.active_experts),
                preload_experts=[],
                reason="prefill-all-gpu",
                strategy=self.name,
            )
        load_experts = list(inp.resident)
        unload_experts = list(inp.to_load)
        # Keep only active experts in each set
        active = set(inp.active_experts)
        load_experts = [e for e in load_experts if e in active]
        unload_experts = [e for e in unload_experts if e in active]
        # Any active not in either (shouldn't happen) -> treat as to_load
        covered = set(load_experts) | set(unload_experts)
        for e in inp.active_experts:
            if e not in covered:
                unload_experts.append(e)

        cpu_q, gpu_q, org = self._hss(load_experts, unload_experts, inp.id_counts)
        return ScheduleOutput(
            cpu_experts=cpu_q,
            gpu_experts=gpu_q,
            preload_experts=[],
            org_indexes=org,
            reason="hss",
            strategy=self.name,
        )

    def _hss(self, load_experts, unload_experts, id_counts):
        gpu_total_time = 0.0
        cpu_total_time = 0.0
        move_total_time = 0.0
        gpu_queue: List[int] = []
        cpu_queue: List[int] = []
        original_gpu_queue: List[int] = []
        original_cpu_queue: List[int] = []

        load_experts_sorted = sorted(
            load_experts, key=lambda idx: _token_count(id_counts, idx), reverse=True
        )
        unload_experts_sorted = sorted(
            unload_experts, key=lambda idx: _token_count(id_counts, idx), reverse=True
        )
        sorted_experts = load_experts_sorted + unload_experts_sorted
        unload_set = set(unload_experts)

        while sorted_experts:
            first_idx = sorted_experts[0]
            last_idx = sorted_experts[-1]
            is_move = first_idx in unload_set
            gpu_time, intercept = self.latency.gpu_with_intercept(
                _token_count(id_counts, first_idx)
            )
            if len(gpu_queue) == 0:
                gpu_time += intercept
            cpu_time, intercept = self.latency.cpu_with_intercept(
                _token_count(id_counts, last_idx)
            )
            if len(cpu_queue) == 0:
                cpu_time += intercept
            if is_move:
                move_time = self.latency.transfer()
                if move_total_time + move_time > gpu_total_time:
                    gpu_time += move_total_time + move_time - gpu_total_time
            if gpu_total_time + gpu_time <= cpu_total_time + cpu_time:
                if is_move:
                    move_total_time += move_time
                gpu_total_time += gpu_time
                gpu_queue.append(first_idx)
                original_gpu_queue.append(
                    load_experts.index(first_idx)
                    if first_idx in load_experts
                    else unload_experts.index(first_idx)
                )
                sorted_experts.pop(0)
            else:
                cpu_total_time += cpu_time
                cpu_queue.append(last_idx)
                original_cpu_queue.append(
                    load_experts.index(last_idx)
                    if last_idx in load_experts
                    else unload_experts.index(last_idx)
                )
                sorted_experts.pop(-1)

        return cpu_queue, gpu_queue, original_cpu_queue + original_gpu_queue


class FiddlerStrategy(ExpertSchedulingStrategy):
    """Per-expert CPU vs GPU cost comparison (Fiddler-style)."""

    name = "fiddler"

    def decide(self, inp: ScheduleInput) -> ScheduleOutput:
        cpu_experts: List[int] = []
        gpu_experts: List[int] = []
        for eid in inp.active_experts:
            tc = _token_count(inp.id_counts, eid)
            resident = eid in inp.resident
            gpu_cost = self.latency.gpu_total(tc, resident=resident, layer=inp.layer_idx, expert_id=eid)
            cpu_cost = self.latency.cpu(tc)
            if cpu_cost < gpu_cost:
                cpu_experts.append(eid)
            else:
                gpu_experts.append(eid)
        return ScheduleOutput(
            cpu_experts=cpu_experts,
            gpu_experts=gpu_experts,
            preload_experts=[],
            reason="fiddler-cost-opt",
            strategy=self.name,
        )


def build_scheduler(name: str, latency: Optional[ExpertLatencyModel] = None, **kwargs) -> ExpertSchedulingStrategy:
    key = (name or "hss").lower()
    if key in ("pdscope", "prefetch_hybrid", "prefetchhybrid", "pd"):
        from ktransformers.scheduling.pdscope_scheduler import PrefetchHybridStrategy

        return PrefetchHybridStrategy(latency=latency, **kwargs)
    mapping = {
        "hss": HSSStrategy,
        "gpuonly": GPUOnlyStrategy,
        "gpu_only": GPUOnlyStrategy,
        "fiddler": FiddlerStrategy,
    }
    cls = mapping.get(key)
    if cls is None:
        raise ValueError(
            f"Unknown scheduler '{name}'. Choose from: hss, gpuonly, fiddler, pdscope"
        )
    return cls(latency=latency)


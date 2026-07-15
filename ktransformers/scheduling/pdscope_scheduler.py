"""PDScope / PrefetchHybrid scheduler ported for HybriMoE ScheduleInput/Output."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from ktransformers.scheduling.latency_model import ExpertLatencyModel
from ktransformers.scheduling.strategies import ExpertSchedulingStrategy, _token_count
from ktransformers.scheduling.types import ScheduleInput, ScheduleOutput


@dataclass
class _Demand:
    layer: int
    expert_id: int
    token_count: int
    score: float
    source: str  # "current" | "predicted"


class PrefetchHybridStrategy(ExpertSchedulingStrategy):
    """LayerScope PDScope-style phase-aware scheduler.

    Prefill: three-step global queue -> ondemand -> bubble preload.
    Decode: Mode A/B/C (and fallback-prefill) based on n_g*.
    """

    name = "pdscope"

    def __init__(
        self,
        latency: Optional[ExpertLatencyModel] = None,
        alpha: float = 0.1,
        t_attn: float = 0.6,
        r_hit: float = 0.8,
        max_preload: Optional[int] = None,
        score_weight: float = 0.5,
        r_hit_adaptive: bool = True,
    ):
        super().__init__(latency=latency)
        self.alpha = float(alpha)
        self.t_attn = float(t_attn)
        self.r_hit = float(r_hit)
        self.r_hit_base = float(r_hit)
        self.max_preload = max_preload
        self.score_weight = float(score_weight)
        self.r_hit_adaptive = bool(r_hit_adaptive)
        self._preload_hit_ema = float(r_hit)
        self._ema_beta = 0.9

    def update_r_hit_from_counters(self, preload_hit: int, preload_request: int) -> None:
        """Online-calibrate r_hit from observed preload hit rate (A-phase enhancement)."""
        if not self.r_hit_adaptive or preload_request <= 0:
            return
        rate = float(preload_hit) / float(preload_request)
        self._preload_hit_ema = self._ema_beta * self._preload_hit_ema + (1.0 - self._ema_beta) * rate
        # Keep in a safe band so ξ does not collapse to always/never prefetch
        self.r_hit = min(0.95, max(0.55, self._preload_hit_ema))

    def decide(self, inp: ScheduleInput) -> ScheduleOutput:
        current = self._build_current_demands(inp)
        future = self._build_future_demands(inp)
        if inp.phase == "prefill":
            return self._schedule_prefill(inp, current, future)
        return self._schedule_decode(inp, current, future)

    def _build_current_demands(self, inp: ScheduleInput) -> List[_Demand]:
        out: List[_Demand] = []
        for eid in inp.active_experts:
            tc = _token_count(inp.id_counts, eid)
            score = float(tc)
            out.append(
                _Demand(
                    layer=inp.layer_idx,
                    expert_id=int(eid),
                    token_count=tc,
                    score=score,
                    source="current",
                )
            )
        return out

    def _build_future_demands(self, inp: ScheduleInput) -> List[_Demand]:
        next_layer = inp.layer_idx + 1
        preds = inp.next_layer_pred or []
        out: List[_Demand] = []
        for item in preds:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                eid, score = int(item[0]), float(item[1])
            else:
                continue
            out.append(
                _Demand(
                    layer=next_layer,
                    expert_id=eid,
                    token_count=1,
                    score=score,
                    source="predicted",
                )
            )
        # Dedup by expert_id keeping max score
        best = {}
        for d in out:
            prev = best.get(d.expert_id)
            if prev is None or d.score > prev.score:
                best[d.expert_id] = d
        return list(best.values())

    def _is_resident(self, inp: ScheduleInput, layer: int, expert_id: int) -> bool:
        if layer == inp.layer_idx:
            return expert_id in inp.resident
        # Future layer: treat as resident if already prefetching/loaded hint via prefetching set
        # (HybriMoE only passes current-layer resident; future residency approximated empty
        #  unless caller put expert ids in prefetching.)
        if layer == inp.layer_idx + 1:
            return expert_id in inp.prefetching
        return False

    def _schedule_prefill(
        self, inp: ScheduleInput, current: List[_Demand], future: List[_Demand]
    ) -> ScheduleOutput:
        current_resident = [d for d in current if self._is_resident(inp, d.layer, d.expert_id)]
        current_non_resident = [d for d in current if not self._is_resident(inp, d.layer, d.expert_id)]
        future_non_resident = [
            d
            for d in future
            if not self._is_resident(inp, d.layer, d.expert_id)
        ]

        combined = current_non_resident + future_non_resident
        combined.sort(key=lambda d: (d.token_count, d.score))

        global_queue = self._select_global_queue(combined)
        current_global = [d for d in global_queue if d.source == "current"]
        ondemand, t_gpu, t_cpu = self._select_current_ondemand(current_global)

        gpu_ids = {d.expert_id for d in current_resident + ondemand}
        gpu = [d.expert_id for d in current if d.expert_id in gpu_ids]
        cpu = [d.expert_id for d in current if d.expert_id not in gpu_ids]
        preload = self._select_preload(global_queue, t_gpu, t_cpu)
        preload_ids = [d.expert_id for d in preload]
        if self.max_preload is not None:
            preload_ids = preload_ids[: self.max_preload]

        return ScheduleOutput(
            cpu_experts=cpu,
            gpu_experts=gpu,
            preload_experts=preload_ids,
            reason="prefill",
            strategy=self.name,
        )

    def _schedule_decode(
        self, inp: ScheduleInput, current: List[_Demand], future: List[_Demand]
    ) -> ScheduleOutput:
        if not current:
            return ScheduleOutput(
                cpu_experts=[],
                gpu_experts=[],
                preload_experts=[],
                reason="decode-empty",
                strategy=self.name,
            )

        k = len(current)
        t_c = self.latency.cpu(1)
        t_g = self.latency.gpu_compute(1)
        n_g_rho = min(
            range(k + 1),
            key=lambda n_g: max(n_g * t_g, (k - n_g) * t_c),
        )

        current_resident = [d for d in current if self._is_resident(inp, d.layer, d.expert_id)]
        current_non_resident = [d for d in current if not self._is_resident(inp, d.layer, d.expert_id)]
        # Prefer higher score first for ondemand / preload picks
        current_non_resident.sort(key=lambda d: (d.score, d.token_count), reverse=True)
        future_non_resident = sorted(
            [d for d in future if not self._is_resident(inp, d.layer, d.expert_id)],
            key=lambda d: (d.score, d.token_count),
            reverse=True,
        )
        next_resident_count = sum(
            1 for d in future if self._is_resident(inp, d.layer, d.expert_id)
        )

        cur_below = len(current_resident) <= n_g_rho
        next_below = next_resident_count <= n_g_rho

        if cur_below and next_below:
            out = self._schedule_prefill(inp, current, future)
            out.reason = "decode-fallback-prefill"
            return out

        if cur_below and not next_below:
            need = min(max(0, n_g_rho - len(current_resident)), len(current_non_resident))
            ondemand = current_non_resident[:need]
            gpu_ids = {d.expert_id for d in current_resident + ondemand}
            gpu = [d.expert_id for d in current if d.expert_id in gpu_ids]
            cpu = [d.expert_id for d in current if d.expert_id not in gpu_ids]
            return ScheduleOutput(
                cpu_experts=cpu,
                gpu_experts=gpu,
                preload_experts=[],
                reason="decode-mode-a",
                strategy=self.name,
            )

        if not cur_below and next_below:
            need_next = max(0, n_g_rho - next_resident_count)
            preload = future_non_resident[:need_next]
            if self.max_preload is not None:
                preload = preload[: self.max_preload]
            gpu = [d.expert_id for d in current_resident]
            gpu_ids = set(gpu)
            cpu = [d.expert_id for d in current if d.expert_id not in gpu_ids]
            return ScheduleOutput(
                cpu_experts=cpu,
                gpu_experts=gpu,
                preload_experts=[d.expert_id for d in preload],
                reason="decode-mode-b",
                strategy=self.name,
            )

        # mode-c: both layers enough resident
        gpu = [d.expert_id for d in current_resident]
        gpu_ids = set(gpu)
        cpu = [d.expert_id for d in current if d.expert_id not in gpu_ids]
        return ScheduleOutput(
            cpu_experts=cpu,
            gpu_experts=gpu,
            preload_experts=[],
            reason="decode-mode-c",
            strategy=self.name,
        )

    def _select_global_queue(self, demands: List[_Demand]) -> List[_Demand]:
        if not demands:
            return []
        for i in range(len(demands)):
            gpu_side = demands[i:]
            cpu_side = demands[:i]
            t_gpu = self.alpha + len(gpu_side) * self.latency.t_io + self.latency.gpu_compute(1)
            t_cpu = sum(self.latency.cpu(d.token_count) for d in cpu_side) + self.t_attn
            if t_gpu < t_cpu:
                return gpu_side
        return []

    def _select_current_ondemand(
        self, current_global: List[_Demand]
    ) -> Tuple[List[_Demand], float, float]:
        if not current_global:
            return [], 0.0, 0.0
        last_t_gpu = 0.0
        last_t_cpu = sum(self.latency.cpu(d.token_count) for d in current_global)
        for i in range(len(current_global) + 1):
            gpu_side = current_global[i:]
            cpu_side = current_global[:i]
            t_compute = sum(self.latency.gpu_compute(d.token_count) for d in gpu_side)
            t_io = len(gpu_side) * self.latency.t_io
            t_gpu = max(t_compute, self.alpha + t_io) + self.latency.gpu_compute(1) if gpu_side else 0.0
            t_cpu = sum(self.latency.cpu(d.token_count) for d in cpu_side)
            last_t_gpu, last_t_cpu = t_gpu, t_cpu
            if gpu_side and t_gpu < t_cpu:
                return gpu_side, t_gpu, t_cpu
        return [], last_t_gpu, last_t_cpu

    def _select_preload(
        self, global_queue: List[_Demand], t_gpu: float, t_cpu: float
    ) -> List[_Demand]:
        t_gap = max(0.0, t_cpu - t_gpu)
        capacity = math.floor((t_gap + self.t_attn) / max(self.latency.t_io, 1e-9))
        if capacity <= 0:
            return []
        xi = (2 * self.r_hit - 1) * self.latency.t_io
        if xi <= 0:
            return []
        future = [d for d in global_queue if d.source == "predicted"]
        future.sort(key=lambda d: (d.score, d.token_count), reverse=True)
        return future[:capacity]


# Alias used in docs / LayerScope naming
PDScopeScheduler = PrefetchHybridStrategy

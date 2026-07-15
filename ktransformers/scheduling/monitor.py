"""Opt-in scheduling / hit-source monitor for HybriMoE."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class HitSourceCounters:
    """Maps HybriMoE placement to LayerScope-style hit sources.

    HybriMoE get_expert_place naming (confusing but historical):
      load_idxs   = already resident on GPU  -> static_gpu_hit
      unload_idxs = need load from CPU/DRAM
        - if expert was in prefetch fetchs list -> preload_hit
        - else -> ondemand_load
    """

    static_gpu_hit: int = 0
    ondemand_load: int = 0
    preload_hit: int = 0
    preload_request: int = 0
    fetch_hit: int = 0  # alias accounting for get_experts_weights fetchs

    def to_dict(self) -> Dict:
        total_gpu = self.static_gpu_hit + self.ondemand_load + self.preload_hit
        return {
            "static_gpu_hit": self.static_gpu_hit,
            "ondemand_load": self.ondemand_load,
            "preload_hit": self.preload_hit,
            "preload_request": self.preload_request,
            "total_gpu_experts": total_gpu,
            "preload_hit_over_request": (
                self.preload_hit / self.preload_request if self.preload_request else 0.0
            ),
        }

    def reset(self) -> None:
        self.static_gpu_hit = 0
        self.ondemand_load = 0
        self.preload_hit = 0
        self.preload_request = 0
        self.fetch_hit = 0


class ExpertSchedulingStatsRecorder:
    """JSONL recorder for expert scheduling decisions (opt-in, default off)."""

    def __init__(self, output_path: Optional[str] = None):
        self.enabled = True
        self.output_path = output_path
        self._records: List[Dict] = []
        self._file_handle = None
        self.hit_source = HitSourceCounters()
        self._call_index = 0
        if self.output_path is not None:
            parent = os.path.dirname(self.output_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._file_handle = open(self.output_path, "a", encoding="utf-8")

    def record(self, record: Dict) -> None:
        if not self.enabled:
            return
        record = dict(record)
        record.setdefault("call_index", self._call_index)
        self._call_index += 1
        self._records.append(record)
        if self._file_handle is not None:
            self._file_handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._file_handle.flush()

    def record_schedule(
        self,
        *,
        strategy: str,
        layer: int,
        phase: str,
        reason: str,
        active_experts: List[int],
        cpu_experts: List[int],
        gpu_experts: List[int],
        preload_experts: Optional[List[int]] = None,
        resident: Optional[List[int]] = None,
        to_load: Optional[List[int]] = None,
        id_counts: Optional[Dict] = None,
        extra: Optional[Dict] = None,
    ) -> None:
        rec = {
            "strategy": strategy,
            "layer": layer,
            "phase": phase,
            "reason": reason,
            "active_experts": list(active_experts),
            "cpu_experts": list(cpu_experts),
            "gpu_experts": list(gpu_experts),
            "preload_experts": list(preload_experts or []),
            "resident": list(resident or []),
            "to_load": list(to_load or []),
        }
        if id_counts is not None:
            rec["id_counts"] = id_counts
        if extra:
            rec.update(extra)
        self.record(rec)

    def record_prefetch(self, *, layer: int, experts: List[int]) -> None:
        n = len(experts)
        self.hit_source.preload_request += n
        self.record(
            {
                "strategy": "prefetch",
                "reason": "prefetch-request",
                "layer": layer,
                "phase": "decode",
                "preload_experts": list(experts),
                "cpu_experts": [],
                "gpu_experts": [],
                "active_experts": [],
            }
        )

    def note_static_hit(self, n: int = 1) -> None:
        self.hit_source.static_gpu_hit += n

    def note_ondemand(self, n: int = 1) -> None:
        self.hit_source.ondemand_load += n

    def note_preload_hit(self, n: int = 1) -> None:
        self.hit_source.preload_hit += n

    @property
    def records(self) -> List[Dict]:
        return list(self._records)

    def reset(self) -> None:
        self._records.clear()
        self.hit_source.reset()
        self._call_index = 0

    def close(self) -> None:
        if self._file_handle is not None:
            self._file_handle.close()
            self._file_handle = None

    def summary(self) -> Dict:
        if not self._records:
            return {"total_calls": 0, "hit_source": self.hit_source.to_dict()}
        by_key: Dict[tuple, Dict] = {}
        for rec in self._records:
            if rec.get("reason") == "prefetch-request":
                continue
            key = (rec.get("strategy", ""), rec.get("phase", ""), rec.get("layer", -1))
            bucket = by_key.setdefault(
                key,
                {
                    "count": 0,
                    "reasons": {},
                    "gpu_total": 0,
                    "cpu_total": 0,
                    "preload_total": 0,
                },
            )
            bucket["count"] += 1
            reason = rec.get("reason", "")
            bucket["reasons"][reason] = bucket["reasons"].get(reason, 0) + 1
            bucket["gpu_total"] += len(rec.get("gpu_experts", []))
            bucket["cpu_total"] += len(rec.get("cpu_experts", []))
            bucket["preload_total"] += len(rec.get("preload_experts", []))
        rows = []
        for (strategy, phase, layer), bucket in sorted(by_key.items()):
            rows.append(
                {
                    "strategy": strategy,
                    "phase": phase,
                    "layer": layer,
                    "calls": bucket["count"],
                    "reasons": bucket["reasons"],
                    "gpu_total": bucket["gpu_total"],
                    "cpu_total": bucket["cpu_total"],
                    "preload_total": bucket["preload_total"],
                }
            )
        return {
            "total_calls": len(self._records),
            "by_layer": rows,
            "hit_source": self.hit_source.to_dict(),
        }

    def print_hit_source(self) -> None:
        d = self.hit_source.to_dict()
        print(
            f"[hit-source] static_gpu_hit={d['static_gpu_hit']} "
            f"ondemand_load={d['ondemand_load']} "
            f"preload_hit={d['preload_hit']} "
            f"preload_request={d['preload_request']} "
            f"preload_hit/request={d['preload_hit_over_request']:.4f}"
        )

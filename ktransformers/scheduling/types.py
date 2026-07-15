"""Scheduling types for LayerScore_hymoe (HybriMoE + LayerScope algorithms)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class ScheduleInput:
    layer_idx: int
    phase: str  # "prefill" | "decode"
    active_experts: List[int]
    id_counts: Any  # Tensor or sequence indexed by expert id
    resident: Set[int]  # already on GPU (HybriMoE get_expert_place load_idxs)
    to_load: Set[int]  # not on GPU (HybriMoE get_expert_place unload_idxs)
    prefetching: Set[int] = field(default_factory=set)
    next_layer_pred: Optional[List[Tuple[int, float]]] = None
    latency: Any = None  # ExpertLatencyModel | None


@dataclass
class ScheduleOutput:
    cpu_experts: List[int]
    gpu_experts: List[int]
    preload_experts: List[int] = field(default_factory=list)
    # Index mapping compatible with original HSS third return value
    org_indexes: Optional[List[int]] = None
    reason: str = ""
    strategy: str = ""


@dataclass
class PlacementSnapshot:
    layer_idx: int
    resident: List[int]
    to_load: List[int]
    prefetching: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "layer": self.layer_idx,
            "resident": list(self.resident),
            "to_load": list(self.to_load),
            "prefetching": list(self.prefetching),
        }

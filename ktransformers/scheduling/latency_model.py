"""Lookup-table expert latency model (from LayerScope, machine-fingerprint profiles)."""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Union


def _lookup_latency(table: Dict[int, float], token_count: int) -> float:
    if not table:
        return 0.0
    if token_count in table:
        return table[token_count]
    max_tc = max(table.keys())
    if token_count >= max_tc:
        return table[max_tc] * token_count / max_tc
    closest = min(table.keys(), key=lambda k: abs(k - token_count))
    return table[closest]


def _table_from_profile_list(items) -> Dict[int, float]:
    """Convert profile expert_cpu/expert_gpu list to {token_count: avg_time_ms}."""
    out: Dict[int, float] = {}
    for item in items:
        out[int(item["token_count"])] = float(item["avg_time_ms"])
    return out


class ExpertLatencyModel:
    def __init__(
        self,
        t_io: float,
        latency_cpu_table: Dict[int, float],
        latency_gpu_table: Dict[int, float],
        cpu_intercept: float = 0.0,
        gpu_intercept: float = 0.0,
    ):
        self.t_io = float(t_io)
        self.latency_cpu_table = {int(k): float(v) for k, v in latency_cpu_table.items()}
        self.latency_gpu_table = {int(k): float(v) for k, v in latency_gpu_table.items()}
        self.cpu_intercept = float(cpu_intercept)
        self.gpu_intercept = float(gpu_intercept)

    @classmethod
    def from_profile_json(cls, path: str) -> "ExpertLatencyModel":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cpu = _table_from_profile_list(data.get("expert_cpu", []))
        gpu = _table_from_profile_list(data.get("expert_gpu", []))
        copy_info = data.get("expert_weight_copy", {})
        t_io = float(copy_info.get("avg_ms", copy_info.get("avg_time_ms", 0.42)))
        cpu_intercept = float(data.get("cpu_intercept_ms", 0.0))
        gpu_intercept = float(data.get("gpu_intercept_ms", 0.0))
        return cls(
            t_io=t_io,
            latency_cpu_table=cpu,
            latency_gpu_table=gpu,
            cpu_intercept=cpu_intercept,
            gpu_intercept=gpu_intercept,
        )

    @classmethod
    def default_hybrimoe_fallback(cls) -> "ExpertLatencyModel":
        """Fallback matching original HybriMoE hard-coded coefficients (approx).

        Original:
          cpu: 1 * token_num + intercept 0.79
          gpu: 0.5 (+ intercept 0 for shared)
          move: 0.4179
        Units are whatever HSS used historically (not necessarily ms).
        """
        token_counts = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
        cpu = {t: float(t) for t in token_counts}
        gpu = {t: 0.5 for t in token_counts}
        return cls(t_io=0.41791011235117914, latency_cpu_table=cpu, latency_gpu_table=gpu, cpu_intercept=0.79)

    def cpu(self, token_count: int) -> float:
        return _lookup_latency(self.latency_cpu_table, max(1, int(token_count)))

    def cpu_with_intercept(self, token_count: int) -> tuple:
        """Return (time, intercept) compatible with old model_cpu_time API."""
        return self.cpu(token_count), self.cpu_intercept

    def gpu_compute(self, token_count: int) -> float:
        return _lookup_latency(self.latency_gpu_table, max(1, int(token_count)))

    def gpu_with_intercept(self, token_count: int) -> tuple:
        return self.gpu_compute(token_count), self.gpu_intercept

    def transfer(self, layer: int = 0, expert_id: int = 0) -> float:
        return self.t_io

    def gpu_total(self, token_count: int, resident: bool, layer: int = 0, expert_id: int = 0) -> float:
        cost = self.gpu_compute(token_count)
        if not resident:
            cost += self.transfer(layer, expert_id)
        return cost


def load_latency_model(path: Optional[str] = None) -> ExpertLatencyModel:
    if path and os.path.isfile(path):
        return ExpertLatencyModel.from_profile_json(path)
    # Search default profiles dir; prefer hybrimoe_default.json
    default_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "benchmark",
        "profiles",
    )
    if path is None and os.path.isdir(default_dir):
        preferred = os.path.join(default_dir, "hybrimoe_default.json")
        if os.path.isfile(preferred):
            return ExpertLatencyModel.from_profile_json(preferred)
        for name in sorted(os.listdir(default_dir)):
            if name.endswith(".json"):
                return ExpertLatencyModel.from_profile_json(os.path.join(default_dir, name))
    return ExpertLatencyModel.default_hybrimoe_fallback()

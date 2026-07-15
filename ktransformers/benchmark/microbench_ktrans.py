#!/usr/bin/env python3
"""Microbench CPU/GPU expert latency + weight copy for HybriMoE scheduling profiles.

Produces JSON under ktransformers/benchmark/profiles/ compatible with
ExpertLatencyModel.from_profile_json.

This script prefers measuring against a live KExpertsCache when a model is
loaded; otherwise it writes a fallback profile from the historical HybriMoE
hard-coded coefficients so scheduling can proceed offline.

Usage (full measure, after install + model available):
  python -m ktransformers.benchmark.microbench_ktrans \\
    --model_path ... --gguf_path ... --optimize_config_path ... \\
    --cache_size 16 --out ktransformers/benchmark/profiles/auto.json

Usage (offline fallback only):
  python -m ktransformers.benchmark.microbench_ktrans --fallback-only \\
    --out ktransformers/benchmark/profiles/hybrimoe_default.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from typing import Dict, List


TOKEN_COUNTS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def _fingerprint() -> str:
    cpu = platform.processor() or platform.machine()
    gpu = "unknown"
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    except Exception:
        pass
    safe_cpu = "".join(c if c.isalnum() or c in "-_" else "_" for c in cpu)[:40]
    return f"{safe_cpu}_{gpu}"


def fallback_profile() -> Dict:
    """Mirror original HybriMoE model_*_time coefficients as a profile table."""
    expert_cpu = [{"token_count": t, "avg_time_ms": float(t)} for t in TOKEN_COUNTS]
    expert_gpu = [{"token_count": t, "avg_time_ms": 0.5} for t in TOKEN_COUNTS]
    return {
        "model_name": "hybrimoe_default_fallback",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "fingerprint": _fingerprint(),
        "note": "Derived from original HSS hard-coded coefs (cpu=1*tok+0.79 intercept, gpu=0.5, move=0.4179)",
        "cpu_intercept_ms": 0.79,
        "expert_cpu": expert_cpu,
        "expert_gpu": expert_gpu,
        "expert_weight_copy": {
            "avg_ms": 0.41791011235117914,
            "trials_ms": [0.41791011235117914],
        },
    }


def _median_ms(samples: List[float]) -> float:
    return float(statistics.median(samples)) if samples else 0.0


def measure_with_cache(args) -> Dict:
    """Best-effort measure using loaded HybriMoE experts path."""
    import torch
    from transformers import AutoConfig

    project = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import sys

    if project not in sys.path:
        sys.path.insert(0, os.path.dirname(project))

    from ktransformers.operators.experts import KExpertsCache
    from ktransformers.optimize.optimize import optimize_and_load_gguf
    from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    torch.set_grad_enabled(False)
    torch.set_default_dtype(config.torch_dtype)
    with torch.device("meta"):
        model = DeepseekV2ForCausalLM(config)
    config.load_size = [args.cache_size] * config.num_hidden_layers
    config.prefetch_size = 0
    optimize_and_load_gguf(model, args.optimize_config_path, args.gguf_path, config)

    cache = KExpertsCache._instance
    device = "cuda:0"
    layer_idx = 0
    # Pick a resident expert if any, else load expert 0
    loaded = list(cache.loaded_experts_idx[device][layer_idx].keys())
    if loaded:
        expert_uid = loaded[0]
    else:
        expert_uid = 0 + layer_idx * cache.expert_num_per_layer
        locks = [torch.cuda.Event() for _ in range(3)]
        cache.load_expert_weights(expert_uid, non_blocking=False, loading_lock=locks)

    # t_io: copy gate/up/down once
    copy_trials = []
    for _ in range(args.trials):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        locks = [torch.cuda.Event() for _ in range(3)]
        # Force unload then reload to measure copy when possible
        try:
            cache.unload_expert_weights(expert_uid)
        except Exception:
            pass
        cache.load_expert_weights(expert_uid, non_blocking=False, loading_lock=locks)
        for ev in locks:
            ev.wait()
        torch.cuda.synchronize()
        copy_trials.append((time.perf_counter() - t0) * 1000.0)

    # GPU compute: matmul through gate/up/down views if present
    expert_gpu = []
    memory_slot = cache.loaded_experts_idx[device][layer_idx].get(expert_uid)
    if memory_slot is not None:
        gate_w = cache.gate_views[device][memory_slot]
        up_w = cache.up_views[device][memory_slot]
        down_w = cache.down_views[device][memory_slot]
        act = torch.nn.SiLU()
        for tc in TOKEN_COUNTS:
            x = torch.randn(tc, gate_w.shape[1], device=device, dtype=gate_w.dtype)
            # warmup
            for _ in range(3):
                h = act(x @ gate_w.T) * (x @ up_w.T)
                _ = h @ down_w.T
            torch.cuda.synchronize()
            samples = []
            for _ in range(args.trials):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                h = act(x @ gate_w.T) * (x @ up_w.T)
                _ = h @ down_w.T
                torch.cuda.synchronize()
                samples.append((time.perf_counter() - t0) * 1000.0)
            expert_gpu.append({"token_count": tc, "avg_time_ms": _median_ms(samples)})
    else:
        expert_gpu = [{"token_count": t, "avg_time_ms": 0.5} for t in TOKEN_COUNTS]

    # CPU: approximate with numpy GEMM on host copies (CPUInfer full path needs more wiring)
    expert_cpu = []
    try:
        import numpy as np

        g = gate_w.detach().float().cpu().numpy()
        u = up_w.detach().float().cpu().numpy()
        d = down_w.detach().float().cpu().numpy()
        for tc in TOKEN_COUNTS:
            x = np.random.randn(tc, g.shape[1]).astype(np.float32)
            for _ in range(2):
                h = (np.maximum(0, x @ g.T) * (x @ u.T))  # rough
                _ = h @ d.T
            samples = []
            for _ in range(args.trials):
                t0 = time.perf_counter()
                h = np.tanh(x @ g.T) * (x @ u.T)
                _ = h @ d.T
                samples.append((time.perf_counter() - t0) * 1000.0)
            expert_cpu.append({"token_count": tc, "avg_time_ms": _median_ms(samples)})
    except Exception:
        expert_cpu = [{"token_count": t, "avg_time_ms": float(t)} for t in TOKEN_COUNTS]

    return {
        "model_name": "deepseek-v2-lite-chat",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "fingerprint": _fingerprint(),
        "expert_cpu": expert_cpu,
        "expert_gpu": expert_gpu,
        "expert_weight_copy": {
            "avg_ms": _median_ms(copy_trials),
            "trials_ms": copy_trials,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fallback-only", action="store_true")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--gguf_path", type=str, default=None)
    parser.add_argument("--optimize_config_path", type=str, default=None)
    parser.add_argument("--cache_size", type=int, default=16)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.fallback_only or not args.model_path:
        profile = fallback_profile()
    else:
        profile = measure_with_cache(args)

    out = args.out
    if out is None:
        base = os.path.join(os.path.dirname(__file__), "profiles")
        os.makedirs(base, exist_ok=True)
        out = os.path.join(base, f"{profile.get('fingerprint', 'default')}.json")
    else:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(f"wrote {out}")
    print(json.dumps({k: profile[k] for k in ("fingerprint", "model_name") if k in profile}, indent=2))


if __name__ == "__main__":
    main()

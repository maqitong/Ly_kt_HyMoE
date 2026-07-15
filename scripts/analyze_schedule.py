#!/usr/bin/env python3
"""Summarize HybriMoE / LayerScore schedule JSONL logs.

Usage:
  python scripts/analyze_schedule.py logs/a1_schedule.jsonl --summary
  python scripts/analyze_schedule.py logs/a1_schedule.jsonl --by-phase
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Dict, List


def load_records(path: str) -> List[Dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def print_summary(records: List[Dict]) -> None:
    schedule_recs = [r for r in records if r.get("reason") != "prefetch-request"]
    prefetch_recs = [r for r in records if r.get("reason") == "prefetch-request"]

    by = defaultdict(lambda: {"count": 0, "gpu": 0, "cpu": 0, "preload": 0, "reasons": defaultdict(int)})
    for r in schedule_recs:
        key = (r.get("strategy", "?"), r.get("phase", "?"), r.get("layer", -1))
        b = by[key]
        b["count"] += 1
        b["gpu"] += len(r.get("gpu_experts", []))
        b["cpu"] += len(r.get("cpu_experts", []))
        b["preload"] += len(r.get("preload_experts", []))
        b["reasons"][r.get("reason", "")] += 1

    print(f"total_records={len(records)} schedule={len(schedule_recs)} prefetch_events={len(prefetch_recs)}")
    print(f"{'strategy':12} {'phase':8} {'layer':5} {'calls':6} {'gpu':6} {'cpu':6} {'preload':7} reasons")
    for (strategy, phase, layer), b in sorted(by.items()):
        reasons = ",".join(f"{k}:{v}" for k, v in sorted(b["reasons"].items()))
        print(
            f"{strategy:12} {phase:8} {layer:5d} {b['count']:6d} "
            f"{b['gpu']:6d} {b['cpu']:6d} {b['preload']:7d} {reasons}"
        )

    # Aggregate hit-ish stats from schedule fields
    total_resident = sum(len(r.get("resident", [])) for r in schedule_recs)
    total_to_load = sum(len(r.get("to_load", [])) for r in schedule_recs)
    total_gpu = sum(len(r.get("gpu_experts", [])) for r in schedule_recs)
    total_cpu = sum(len(r.get("cpu_experts", [])) for r in schedule_recs)
    pref_experts = sum(len(r.get("preload_experts", [])) for r in prefetch_recs)
    print("---")
    print(f"agg resident_slots={total_resident} to_load_slots={total_to_load}")
    print(f"agg gpu_assign={total_gpu} cpu_assign={total_cpu} prefetch_request_experts={pref_experts}")
    if total_gpu + total_cpu:
        print(f"cpu_share={total_cpu / (total_gpu + total_cpu):.4f}")


def print_by_phase(records: List[Dict]) -> None:
    by_phase = defaultdict(lambda: {"calls": 0, "gpu": 0, "cpu": 0})
    for r in records:
        if r.get("reason") == "prefetch-request":
            continue
        p = r.get("phase", "?")
        by_phase[p]["calls"] += 1
        by_phase[p]["gpu"] += len(r.get("gpu_experts", []))
        by_phase[p]["cpu"] += len(r.get("cpu_experts", []))
    for phase, b in sorted(by_phase.items()):
        total = b["gpu"] + b["cpu"]
        share = b["cpu"] / total if total else 0.0
        print(f"phase={phase} calls={b['calls']} gpu={b['gpu']} cpu={b['cpu']} cpu_share={share:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=str)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--by-phase", action="store_true")
    args = parser.parse_args()
    records = load_records(args.jsonl)
    if not records:
        print("empty log")
        return
    if args.by_phase:
        print_by_phase(records)
    else:
        # default to summary
        print_summary(records)


if __name__ == "__main__":
    main()

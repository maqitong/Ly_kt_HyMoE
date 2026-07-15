"""Unit tests for LayerScore scheduling strategies (no GPU required)."""

from __future__ import annotations

import json
import os
import sys
import tempfile

import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from ktransformers.scheduling.latency_model import ExpertLatencyModel, load_latency_model
from ktransformers.scheduling.monitor import ExpertSchedulingStatsRecorder
from ktransformers.scheduling.strategies import FiddlerStrategy, GPUOnlyStrategy, HSSStrategy, build_scheduler
from ktransformers.scheduling.types import ScheduleInput


def _id_counts(mapping):
    t = torch.zeros(64, dtype=torch.int64)
    for k, v in mapping.items():
        t[k] = v
    return t


def test_gpuonly_empty_cpu():
    s = GPUOnlyStrategy()
    out = s.decide(
        ScheduleInput(
            layer_idx=0,
            phase="decode",
            active_experts=[1, 2, 3],
            id_counts=_id_counts({1: 1, 2: 1, 3: 1}),
            resident={1},
            to_load={2, 3},
        )
    )
    assert out.cpu_experts == []
    assert out.gpu_experts == [1, 2, 3]


def test_hss_prefill_all_gpu():
    s = HSSStrategy(ExpertLatencyModel.default_hybrimoe_fallback())
    out = s.decide(
        ScheduleInput(
            layer_idx=0,
            phase="prefill",
            active_experts=[0, 1, 2],
            id_counts=_id_counts({0: 10, 1: 10, 2: 10}),
            resident={0},
            to_load={1, 2},
        )
    )
    assert out.cpu_experts == []
    assert set(out.gpu_experts) == {0, 1, 2}
    assert out.reason == "prefill-all-gpu"


def test_hss_decode_splits():
    s = HSSStrategy(ExpertLatencyModel.default_hybrimoe_fallback())
    # Many tokens on to_load experts -> may push some to CPU
    out = s.decide(
        ScheduleInput(
            layer_idx=1,
            phase="decode",
            active_experts=[0, 1, 2, 3],
            id_counts=_id_counts({0: 1, 1: 1, 2: 1, 3: 1}),
            resident={0, 1},
            to_load={2, 3},
        )
    )
    assert set(out.cpu_experts) | set(out.gpu_experts) == {0, 1, 2, 3}
    assert len(out.cpu_experts) + len(out.gpu_experts) == 4


def test_fiddler_prefers_cpu_when_transfer_expensive():
    # Huge t_io makes non-resident GPU path costly
    lat = ExpertLatencyModel(
        t_io=100.0,
        latency_cpu_table={1: 1.0},
        latency_gpu_table={1: 0.5},
    )
    s = FiddlerStrategy(lat)
    out = s.decide(
        ScheduleInput(
            layer_idx=0,
            phase="decode",
            active_experts=[0, 1],
            id_counts=_id_counts({0: 1, 1: 1}),
            resident={0},
            to_load={1},
        )
    )
    assert 0 in out.gpu_experts
    assert 1 in out.cpu_experts


def test_build_scheduler_names():
    assert build_scheduler("hss").name == "hss"
    assert build_scheduler("gpuonly").name == "gpuonly"
    assert build_scheduler("fiddler").name == "fiddler"


def test_recorder_jsonl():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "s.jsonl")
        rec = ExpertSchedulingStatsRecorder(output_path=path)
        rec.record_schedule(
            strategy="hss",
            layer=0,
            phase="decode",
            reason="hss",
            active_experts=[1, 2],
            cpu_experts=[2],
            gpu_experts=[1],
        )
        rec.note_static_hit(3)
        rec.close()
        lines = open(path, encoding="utf-8").read().strip().splitlines()
        assert len(lines) == 1
        obj = json.loads(lines[0])
        assert obj["cpu_experts"] == [2]
        assert rec.hit_source.static_gpu_hit == 3


def test_load_default_profile():
    profile = os.path.join(
        PROJECT,
        "ktransformers",
        "benchmark",
        "profiles",
        "hybrimoe_default.json",
    )
    assert os.path.isfile(profile)
    lm = load_latency_model(profile)
    assert lm.cpu(1) == 1.0
    assert lm.gpu_compute(1) == 0.5
    assert abs(lm.transfer() - 0.41791011235117914) < 1e-6


def test_pdscope_prefill_and_modes():
    from ktransformers.scheduling.pdscope_scheduler import PrefetchHybridStrategy

    # Use small t_io so preload capacity can be > 0 when CPU side is heavy
    lat = ExpertLatencyModel(
        t_io=0.5,
        latency_cpu_table={1: 5.0, 8: 40.0, 16: 80.0},
        latency_gpu_table={1: 0.1},
        cpu_intercept=0.0,
    )
    s = PrefetchHybridStrategy(latency=lat, alpha=0.1, t_attn=2.0, r_hit=0.9, max_preload=4)

    # Prefill with future preds
    out = s.decide(
        ScheduleInput(
            layer_idx=0,
            phase="prefill",
            active_experts=[0, 1, 2, 3],
            id_counts=_id_counts({0: 16, 1: 8, 2: 1, 3: 1}),
            resident={0},
            to_load={1, 2, 3},
            prefetching=set(),
            next_layer_pred=[(10, 0.9), (11, 0.8), (12, 0.1)],
        )
    )
    assert out.strategy == "pdscope"
    assert set(out.cpu_experts) | set(out.gpu_experts) == {0, 1, 2, 3}

    # Decode mode-c: both layers have more residents than n_g*
    # With t_c≈t_g, n_g* ≈ k/2; need resident_count > n_g*
    lat_c = ExpertLatencyModel(
        t_io=0.5,
        latency_cpu_table={1: 1.0},
        latency_gpu_table={1: 1.0},
    )
    s_c = PrefetchHybridStrategy(latency=lat_c, alpha=0.0, t_attn=0.6, r_hit=0.9)
    out_c = s_c.decide(
        ScheduleInput(
            layer_idx=1,
            phase="decode",
            active_experts=[0, 1, 2, 3],
            id_counts=_id_counts({0: 1, 1: 1, 2: 1, 3: 1}),
            resident={0, 1, 2},  # 3 > n_g*(=2)
            to_load={3},
            prefetching={5, 6, 7},  # next-layer already resident (3 > 2)
            next_layer_pred=[(5, 1.0), (6, 1.0), (7, 1.0)],
        )
    )
    assert out_c.reason == "decode-mode-c", out_c.reason
    assert out_c.preload_experts == []
    assert set(out_c.gpu_experts) == {0, 1, 2}
    assert out_c.cpu_experts == [3]

    # Decode mode-a: current under-resident, next ok (resident_next > n_g*)
    lat_ab = ExpertLatencyModel(
        t_io=0.5,
        latency_cpu_table={1: 1.0},
        latency_gpu_table={1: 1.0},
    )
    s_ab = PrefetchHybridStrategy(latency=lat_ab, alpha=0.0, t_attn=0.6, r_hit=0.9, max_preload=4)
    # k=4, n_g*=2; current resident=1 <=2; next resident=4 >2
    out_a = s_ab.decide(
        ScheduleInput(
            layer_idx=1,
            phase="decode",
            active_experts=[0, 1, 2, 3],
            id_counts=_id_counts({0: 1, 1: 1, 2: 1, 3: 1}),
            resident={0},
            to_load={1, 2, 3},
            prefetching={10, 11, 12, 13},
            next_layer_pred=[(10, 1.0), (11, 1.0), (12, 1.0), (13, 1.0)],
        )
    )
    assert out_a.reason == "decode-mode-a", out_a.reason
    assert len(out_a.gpu_experts) >= 1
    assert out_a.preload_experts == []

    # Decode mode-b: current ok (resident > n_g*), next needs preload
    out_b = s_ab.decide(
        ScheduleInput(
            layer_idx=1,
            phase="decode",
            active_experts=[0, 1, 2, 3],
            id_counts=_id_counts({0: 1, 1: 1, 2: 1, 3: 1}),
            resident={0, 1, 2},
            to_load={3},
            prefetching=set(),
            next_layer_pred=[(20, 0.9), (21, 0.8), (22, 0.7)],
        )
    )
    assert out_b.reason == "decode-mode-b", out_b.reason
    assert len(out_b.preload_experts) >= 1


def test_build_scheduler_pdscope():
    s = build_scheduler("pdscope")
    assert s.name == "pdscope"


def test_predictor_priority():
    from ktransformers.scheduling.predictor import predict_from_priority_scores

    scores = torch.zeros(3 * 4)
    scores[4 + 1] = 0.9  # layer1 expert1
    scores[4 + 2] = 0.5
    pred = predict_from_priority_scores(scores, layer_idx=0, num_experts=4, top_k=2)
    assert pred[0][0] == 1


def test_fuse_prefers_gate():
    from ktransformers.scheduling.predictor import fuse_candidates

    fused = fuse_candidates(
        score_ranked=[(1, 1.0), (2, 0.1)],
        gate_ranked=[(3, 1.0), (1, 0.2)],
        w=0.3,
        top_k=2,
    )
    assert fused[0][0] in (3, 1)


def test_r_hit_adaptive():
    from ktransformers.scheduling.pdscope_scheduler import PrefetchHybridStrategy

    s = PrefetchHybridStrategy(r_hit=0.8, r_hit_adaptive=True)
    s.update_r_hit_from_counters(preload_hit=9, preload_request=10)
    assert 0.55 <= s.r_hit <= 0.95


if __name__ == "__main__":
    test_gpuonly_empty_cpu()
    test_hss_prefill_all_gpu()
    test_hss_decode_splits()
    test_fiddler_prefers_cpu_when_transfer_expensive()
    test_build_scheduler_names()
    test_recorder_jsonl()
    test_load_default_profile()
    test_pdscope_prefill_and_modes()
    test_build_scheduler_pdscope()
    test_predictor_priority()
    test_fuse_prefers_gate()
    test_r_hit_adaptive()
    print("all scheduling unit tests passed")

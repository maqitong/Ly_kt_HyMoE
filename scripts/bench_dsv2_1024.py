#!/usr/bin/env python3
"""Benchmark DeepSeek-V2-Lite on HybriMoE for table numbers (prompt=1024, decode tok/s)."""

from __future__ import annotations

import argparse
import os
import platform
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

# Import order matters (avoid circular import with modeling_deepseek <-> experts).
from ktransformers.operators.experts import (  # noqa: F401
    KExpertsCache,
    configure_scheduling,
    register_model_gates,
)
from ktransformers.optimize.optimize import optimize_and_load_gguf
from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM
from ktransformers.models.modeling_deepseek_v3 import DeepseekV3ForCausalLM
from ktransformers.models.modeling_llama import LlamaForCausalLM
from ktransformers.models.modeling_mixtral import MixtralForCausalLM
from ktransformers.models.modeling_qwen2_moe import Qwen2MoeForCausalLM
from ktransformers.server.config.config import Config
from ktransformers.util.utils import get_compute_capability, prefill_and_generate
from ktransformers.operators.flashinfer_wrapper import flashinfer_enabled
from ktransformers.util.vendors import GPUVendor, device_manager
from ktransformers.scheduling.monitor import ExpertSchedulingStatsRecorder

CUSTOM_MODELS = {
    "DeepseekV2ForCausalLM": DeepseekV2ForCausalLM,
    "DeepseekV3ForCausalLM": DeepseekV3ForCausalLM,
    "Qwen2MoeForCausalLM": Qwen2MoeForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
    "MixtralForCausalLM": MixtralForCausalLM,
}


def build_input_ids(tokenizer, input_len: int, prompt_text: str | None = None) -> torch.Tensor:
    """Build a chat-style input padded/truncated to exactly input_len tokens."""
    if prompt_text:
        base = prompt_text
        messages = [{"role": "user", "content": base}]
    else:
        base = (
            "Please write a detailed technical explanation of Mixture-of-Experts inference, "
            "covering expert routing, GPU-CPU offloading, KV cache, prefetching, and cache "
            "management. Include concrete examples and step-by-step reasoning. "
        )
        messages = [{"role": "user", "content": base * 8}]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    if ids.shape[1] < input_len:
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        # repeat content tokens to fill (avoid all-pad which may be unrealistic)
        content = ids[0].tolist()
        while len(content) < input_len:
            content.extend(content[1 : max(2, len(content) // 2)] or content)
        ids = torch.tensor([content[:input_len]], dtype=torch.long)
    else:
        ids = ids[:, :input_len]
    assert ids.shape[1] == input_len, (ids.shape, input_len)
    return ids


def load_sharegpt_prompt(dataset_path: str, seed: int = 42) -> str:
    import json
    import random

    rng = random.Random(seed)
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    prompts = []
    for conv in data:
        for turn in conv.get("conversations", []):
            if turn.get("from") == "human":
                prompts.append(turn["value"])
                break
    if not prompts:
        raise ValueError(f"no human prompts in {dataset_path}")
    return rng.choice(prompts)


def load_model(args, recorder=None):
    configure_scheduling(
        recorder=recorder,
        scheduler=getattr(args, "scheduler", "hss"),
        latency_profile=getattr(args, "latency_profile", None),
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    torch.set_grad_enabled(False)
    torch.set_default_dtype(config.torch_dtype)

    with torch.device("meta"):
        arch = config.architectures[0]
        if arch in CUSTOM_MODELS:
            model = CUSTOM_MODELS[arch](config)
        else:
            model = AutoModelForCausalLM.from_config(
                config, trust_remote_code=True, attn_implementation="flash_attention_2"
            )

    load_size = [args.cache_size] * config.num_hidden_layers
    config.load_size = load_size
    config.prefetch_size = args.prefetch_size
    optimize_and_load_gguf(model, args.optimize_config_path, args.gguf_path, config)
    n_gates = register_model_gates(model)
    if n_gates:
        print(f"[scheduling] registered {n_gates} MoE gates for GatePredictor")
    # Re-apply in case cache singleton existed from a prior run in-process
    configure_scheduling(
        recorder=recorder,
        scheduler=getattr(args, "scheduler", "hss"),
        latency_profile=getattr(args, "latency_profile", None),
    )

    try:
        model.generation_config = GenerationConfig.from_pretrained(args.model_path)
    except Exception:
        model.generation_config = GenerationConfig(
            temperature=0.6, top_p=0.95, do_sample=False
        )
    # Force deterministic length for decode throughput (avoid early EOS stop).
    model.generation_config.do_sample = False
    model.generation_config.eos_token_id = None
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = tokenizer.eos_token_id
    model.eval()
    return tokenizer, config, model


class _NoEarlyStopTokenizer:
    """Proxy tokenizer so prefill_and_generate does not stop early on EOS."""

    def __init__(self, tok):
        object.__setattr__(self, "_tok", tok)

    @property
    def eos_token_id(self):
        return None

    def decode(self, *args, **kwargs):
        text = self._tok.decode(*args, **kwargs)
        # Defeat the hardcoded '<|im_end|>' early-stop branch in utils.py
        if text == "<|im_end|>":
            return "<cont>"
        return text

    def __getattr__(self, name):
        return getattr(self._tok, name)


def run_once(model, tokenizer, config, input_ids, output_tokens: int):
    bench_tok = _NoEarlyStopTokenizer(tokenizer)

    system = platform.system()
    use_flashinfer = (
        system != "Windows"
        and config.architectures[0] in ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM")
        and flashinfer_enabled
        and get_compute_capability() >= 8
        and device_manager.gpu_vendor == GPUVendor.NVIDIA
    )
    if use_flashinfer:
        tokens, prefill_time, decode_count, decode_time = prefill_and_generate(
            model,
            bench_tok,
            input_ids.cuda(),
            output_tokens,
            use_cuda_graph=False,
            use_flashinfer_mla=True,
            num_heads=config.num_attention_heads,
            head_dim_ckv=config.kv_lora_rank,
            head_dim_kpe=config.qk_rope_head_dim,
            q_head_dim=config.qk_rope_head_dim + config.qk_nope_head_dim,
        )
    else:
        tokens, prefill_time, decode_count, decode_time = prefill_and_generate(
            model,
            bench_tok,
            input_ids.cuda(),
            output_tokens,
            use_cuda_graph=False,
        )

    prefill_tps = input_ids.shape[1] / prefill_time if prefill_time > 0 else 0.0
    decode_tps = decode_count / decode_time if decode_time > 0 else 0.0
    return {
        "prefill_tokens": input_ids.shape[1],
        "prefill_time_s": prefill_time,
        "prefill_tok_s": prefill_tps,
        "decode_tokens": decode_count,
        "decode_time_s": decode_time,
        "decode_tok_s": decode_tps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--gguf_path", type=str, required=True)
    parser.add_argument("--optimize_config_path", type=str, required=True)
    parser.add_argument("--cache_size", type=int, default=16)
    parser.add_argument("--prefetch_size", type=int, default=4)
    parser.add_argument("--input_len", type=int, default=1024)
    parser.add_argument("--output_tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--cpu_infer", type=int, default=None)
    parser.add_argument("--scheduler", type=str, default="hss", choices=["hss", "gpuonly", "fiddler", "pdscope"])
    parser.add_argument("--latency_profile", type=str, default=None)
    parser.add_argument("--record-expert-schedule", action="store_true")
    parser.add_argument("--expert-schedule-log", type=str, default=None)
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional ShareGPT JSON; samples one human prompt (LayerScope-style).",
    )
    parser.add_argument("--dataset-seed", type=int, default=42)
    args = parser.parse_args()

    if args.cpu_infer is not None:
        Config().cpu_infer = args.cpu_infer

    recorder = None
    if args.record_expert_schedule or args.expert_schedule_log:
        recorder = ExpertSchedulingStatsRecorder(output_path=args.expert_schedule_log)

    print("=== Loading model ===")
    print(f"scheduler={args.scheduler} latency_profile={args.latency_profile}")
    tokenizer, config, model = load_model(args, recorder=recorder)
    prompt_text = None
    if args.dataset:
        prompt_text = load_sharegpt_prompt(args.dataset, seed=args.dataset_seed)
        print(f"[dataset] sampled ShareGPT prompt chars={len(prompt_text)}")
    input_ids = build_input_ids(tokenizer, args.input_len, prompt_text=prompt_text)
    print(f"input_ids shape: {tuple(input_ids.shape)}")
    print(
        f"cache_size={args.cache_size} prefetch_size={args.prefetch_size} "
        f"input_len={args.input_len} output_tokens={args.output_tokens}"
    )

    for i in range(args.warmup):
        print(f"\n=== Warmup {i + 1}/{args.warmup} ===")
        run_once(model, tokenizer, config, input_ids, args.output_tokens)

    if recorder is not None:
        recorder.reset()

    results = []
    for i in range(args.runs):
        print(f"\n=== Run {i + 1}/{args.runs} ===")
        r = run_once(model, tokenizer, config, input_ids, args.output_tokens)
        results.append(r)
        print(
            f"[RUN {i + 1}] Prompt({args.input_len}) prefill={r['prefill_tok_s']:.2f} tok/s | "
            f"decode={r['decode_tok_s']:.2f} tok/s "
            f"(decode_tokens={r['decode_tokens']})"
        )

    avg_prefill = sum(r["prefill_tok_s"] for r in results) / len(results)
    avg_decode = sum(r["decode_tok_s"] for r in results) / len(results)

    print("\n" + "=" * 60)
    print("TABLE FILL (RTX 4090 / HybriMoE / DS-2 Lite)")
    print(f"  scheduler: {args.scheduler}")
    print(f"  Prompt Length {args.input_len} (prefill tok/s): {avg_prefill:.2f}")
    print(f"  Decode (tok/s):                               {avg_decode:.2f}")
    print("=" * 60)
    if recorder is not None:
        recorder.print_hit_source()
        print("[schedule] summary calls=", recorder.summary().get("total_calls"))
        recorder.close()
    print(
        "Note: paper table uses DS-2; this bench is DeepSeek-V2-Lite-Chat Q4_K_M "
        "with HybriMoE cache/prefetch settings above."
    )


if __name__ == "__main__":
    main()

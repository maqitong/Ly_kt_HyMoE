"""Next-layer expert predictors for bubble-driven prefetch."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# layer_idx -> MoEGate module (registered on first MoE forward)
_LAYER_GATES: Dict[int, nn.Module] = {}
# layer_idx -> latest gate prediction for layer+1: List[(expert_id, score)]
_PENDING_GATE_PRED: Dict[int, List[Tuple[int, float]]] = {}


def register_layer_gate(layer_idx: int, gate: nn.Module) -> None:
    if layer_idx is None:
        return
    _LAYER_GATES[int(layer_idx)] = gate


def clear_gate_registry() -> None:
    _LAYER_GATES.clear()
    _PENDING_GATE_PRED.clear()


def predict_from_priority_scores(
    priority_scores: torch.Tensor,
    layer_idx: int,
    num_experts: int,
    top_k: int = 16,
) -> List[Tuple[int, float]]:
    """Use EMA priority scores of layer+1 as future demand proxy."""
    next_layer = layer_idx + 1
    start = next_layer * num_experts
    end = start + num_experts
    if start >= len(priority_scores) or top_k <= 0:
        return []
    slice_scores = priority_scores[start:end]
    if hasattr(slice_scores, "detach"):
        slice_scores = slice_scores.detach()
    k = min(int(top_k), int(slice_scores.numel()))
    if k <= 0:
        return []
    if not isinstance(slice_scores, torch.Tensor):
        slice_scores = torch.tensor(slice_scores, dtype=torch.float32)
    vals, idxs = torch.topk(slice_scores.float().cpu(), k)
    return [(int(i), float(v)) for i, v in zip(idxs.tolist(), vals.tolist())]


@torch.no_grad()
def predict_from_next_gate(
    hidden_states: torch.Tensor,
    current_layer: int,
    top_k: Optional[int] = None,
) -> List[Tuple[int, float]]:
    """Run next layer's MoEGate on current hidden states (LayerScope GatePredictor).

    Returns aggregated (expert_id, score) over the batch/seq by summing top-k weights.
    """
    next_layer = current_layer + 1
    gate = _LAYER_GATES.get(next_layer)
    if gate is None or hidden_states is None:
        return []
    try:
        # MoEGate expects [B, S, H]
        hs = hidden_states
        if hs.dim() == 2:
            hs = hs.unsqueeze(0)
        out = gate(hs)
        # DeepSeek MoEGate returns (topk_idx, topk_weight, aux_loss) or similar
        if isinstance(out, tuple) and len(out) >= 2:
            topk_idx, topk_weight = out[0], out[1]
        else:
            return []
        if top_k is None:
            top_k = int(topk_idx.shape[-1])
        # Aggregate scores across tokens
        flat_idx = topk_idx.reshape(-1).detach().cpu()
        flat_w = topk_weight.reshape(-1).detach().float().cpu()
        scores: Dict[int, float] = {}
        for i, w in zip(flat_idx.tolist(), flat_w.tolist()):
            eid = int(i)
            scores[eid] = scores.get(eid, 0.0) + float(w)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[: max(int(top_k) * 4, 16)]
    except Exception:
        return []


def set_pending_gate_pred(layer_idx: int, pred: List[Tuple[int, float]]) -> None:
    _PENDING_GATE_PRED[int(layer_idx)] = list(pred or [])


def pop_pending_gate_pred(layer_idx: int) -> List[Tuple[int, float]]:
    return list(_PENDING_GATE_PRED.pop(int(layer_idx), []))


def peek_pending_gate_pred(layer_idx: int) -> List[Tuple[int, float]]:
    return list(_PENDING_GATE_PRED.get(int(layer_idx), []))


def fuse_candidates(
    score_ranked: List[Tuple[int, float]],
    gate_ranked: Optional[List[Tuple[int, float]]] = None,
    w: float = 0.5,
    top_k: int = 16,
) -> List[Tuple[int, float]]:
    """Fuse priority-score ranking with gate prediction ranking.

    w: weight on score_ranked; (1-w) on gate_ranked.
    Prefer gate when available by defaulting w=0.3 in callers for pdscope.
    """
    gate_ranked = gate_ranked or []
    scores = {}

    def _norm_map(items: List[Tuple[int, float]]):
        if not items:
            return {}
        vals = [s for _, s in items]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) if hi > lo else 1.0
        return {eid: (s - lo) / span for eid, s in items}

    a = _norm_map(score_ranked)
    b = _norm_map(gate_ranked)
    keys = set(a) | set(b)
    if not keys:
        return []
    # If only one side exists, use it fully
    if not a:
        w_eff = 0.0
    elif not b:
        w_eff = 1.0
    else:
        w_eff = w
    for eid in keys:
        scores[eid] = w_eff * a.get(eid, 0.0) + (1.0 - w_eff) * b.get(eid, 0.0)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]

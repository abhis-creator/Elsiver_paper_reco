"""Build ACP-R models and extract embeddings for AdaptiveAlphaNet."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from data_utils import DatasetResult
from models import MF, NCF, Hybrid, build_hybrid_content, get_device

EMBED_DIM = 64
POINTWISE_MODELS = ("MF", "NCF", "Hybrid")
ALL_MODELS = ("MF", "NCF", "Hybrid", "BPR")


def build_acpr_model(
    model_name: str,
    data: DatasetResult,
    dim: int = EMBED_DIM,
    lambda_cb: float = 0.5,
    device: torch.device | None = None,
) -> nn.Module:
    dev = device or get_device()
    if model_name in ("MF", "BPR"):
        return MF(data.n_users, data.n_items, dim=dim, device=dev)
    if model_name == "NCF":
        return NCF(data.n_users, data.n_items, dim=dim, device=dev)
    if model_name == "Hybrid":
        model = Hybrid(data.n_users, data.n_items, dim=dim, lambda_cb=lambda_cb, device=dev)
        up, it = build_hybrid_content(
            data.train_df, data.user2idx, data.item2idx, text_col=None
        )
        model.set_content_features(up, it)
        return model
    raise ValueError(f"Unknown model: {model_name}")


# Backward-compatible alias
build_phase2_model = build_acpr_model


def get_user_item_embeddings(
    model: nn.Module, u_idx: torch.Tensor, i_idx: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (user_emb, item_emb) each (B, EMBED_DIM) for AdaptiveAlphaNet."""
    if isinstance(model, MF):
        return model.user_emb(u_idx), model.item_emb(i_idx)
    if isinstance(model, NCF):
        return model.user_emb_gmf(u_idx), model.item_emb_gmf(i_idx)
    if isinstance(model, Hybrid):
        return model.mf.user_emb(u_idx), model.mf.item_emb(i_idx)
    raise TypeError(f"Unsupported model type: {type(model)}")


def is_bpr_model(model_name: str) -> bool:
    return model_name == "BPR"


def variant_labels(model_name: str, ablated: bool = False) -> Tuple[str, str, str]:
    """Base, fixed RevLoss, adaptive RevLoss variant names for CSV."""
    suffix = " [ablated]" if ablated else ""
    if model_name == "BPR":
        return (
            f"Base {model_name}",
            f"{model_name} + RevBPR (fixed alpha)",
            f"{model_name} + Adaptive RevBPR{suffix}",
        )
    return (
        f"Base {model_name}",
        f"{model_name} + RevBCE (fixed alpha)",
        f"{model_name} + Adaptive RevBCE{suffix}",
    )

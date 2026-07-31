"""
Adaptive revenue-aware training for MF, NCF, Hybrid (pointwise) and BPR (pairwise).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_utils import DatasetResult
from engine import evaluate
from acpr.adaptive_net import AdaptiveAlphaNet
from acpr.model_utils import get_user_item_embeddings

# Re-export for backward compatibility
__all__ = [
    "run_training_adaptive",
    "adaptive_rev_bce_pos_only",
    "_prep_time_bounds",
    "_row_time_norm",
    "_user_degrees",
    "_interaction_time_norm",
]


def _timestamp_column(train_df: pd.DataFrame) -> str:
    for c in ("timestamp", "InvoiceDate"):
        if c in train_df.columns:
            return c
    raise ValueError("train_df needs a timestamp column (timestamp or InvoiceDate)")


def _prep_time_bounds(train_df: pd.DataFrame) -> Tuple[str, float, float]:
    col = _timestamp_column(train_df)
    ts = pd.to_datetime(train_df[col], errors="coerce")
    t_num = ts.astype(np.int64).to_numpy(dtype=np.float64)
    finite = np.isfinite(t_num)
    if finite.any():
        t_min = float(np.min(t_num[finite]))
        t_max = float(np.max(t_num[finite]))
        if t_max <= t_min:
            t_max = t_min + 1.0
    else:
        t_min, t_max = 0.0, 1.0
    return col, t_min, t_max


def _row_time_norm(train_df: pd.DataFrame, t_col: str, t_min: float, t_max: float) -> np.ndarray:
    ts = pd.to_datetime(train_df[t_col], errors="coerce")
    t_num = ts.astype(np.int64).to_numpy(dtype=np.float64)
    denom = max(t_max - t_min, 1.0)
    out = np.where(np.isfinite(t_num), np.clip((t_num - t_min) / denom, 0.0, 1.0), 0.5)
    return out.astype(np.float32)


def _interaction_time_norm(train_df: pd.DataFrame) -> Dict[Tuple[Any, Any], float]:
    t_col, t_min, t_max = _prep_time_bounds(train_df)
    arr = _row_time_norm(train_df, t_col, t_min, t_max)
    out: Dict[Tuple[Any, Any], float] = {}
    for (_, row), t in zip(train_df.iterrows(), arr):
        out[(row["user_id"], row["item_id"])] = float(t)
    return out


def _user_degrees(train_df: pd.DataFrame) -> Dict[Any, float]:
    cnt = train_df.groupby("user_id").size().to_dict()
    if not cnt:
        return {}
    vals = np.array(list(cnt.values()), dtype=np.float64)
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax <= vmin:
        vmax = vmin + 1.0
    return {u: float((cnt[u] - vmin) / (vmax - vmin)) for u in cnt}


def adaptive_rev_bce_pos_only(
    p: torch.Tensor,
    r_tilde: torch.Tensor,
    alpha_ui: torch.Tensor,
) -> torch.Tensor:
    p = p.clamp(1e-7, 1.0 - 1e-7)
    ones = torch.ones_like(p)
    bce = F.binary_cross_entropy(p, ones, reduction="none")
    rev = -alpha_ui * r_tilde * p.log()
    return (bce + rev).mean()


def _context_tensor(
    u_idx: torch.Tensor,
    i_idx: torch.Tensor,
    users: List[Any],
    user_degree_norm: Dict[Any, float],
    item_avg_tensor: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    u_deg = torch.tensor(
        [user_degree_norm.get(u, 0.5) for u in users], dtype=torch.float32, device=device
    )
    ctx = item_avg_tensor[i_idx]
    return 0.5 * (ctx + u_deg)


def train_epoch_adaptive_pointwise(
    model: nn.Module,
    alpha_net: AdaptiveAlphaNet,
    optimizer: torch.optim.Optimizer,
    data: DatasetResult,
    device: torch.device,
    batch_size: int,
    neg_per_pos: int,
    time_norm_by_row: np.ndarray,
    user_degree_norm: Dict[Any, float],
    item_avg_tensor: torch.Tensor,
) -> float:
    model.train()
    alpha_net.train()
    train_df = data.train_df
    user2idx = data.user2idx
    item2idx = data.item2idx
    n_items = data.n_items
    rev_norm = data.revenue_normalized
    rows = train_df[["user_id", "item_id"]].copy()
    rows["_t"] = time_norm_by_row
    rows = rows.values
    np.random.shuffle(rows)
    idx2item = {v: k for k, v in item2idx.items()}
    train_items_per_user = train_df.groupby("user_id")["item_id"].apply(set).to_dict()

    total_loss = 0.0
    n_batches = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        users = batch[:, 0].tolist()
        items_pos = batch[:, 1].tolist()
        t_norm_np = batch[:, 2].astype(np.float32)

        u_idx = torch.tensor([user2idx[u] for u in users], dtype=torch.long, device=device)
        i_pos_idx = torch.tensor([item2idx[i] for i in items_pos], dtype=torch.long, device=device)
        r_list = [rev_norm.get(u, {}).get(i, 0.0) for u, i in zip(users, items_pos)]
        r_tilde = torch.tensor(r_list, dtype=torch.float32, device=device)
        t_norm = torch.tensor(t_norm_np, dtype=torch.float32, device=device)
        combined_ctx = _context_tensor(
            u_idx, i_pos_idx, users, user_degree_norm, item_avg_tensor, device
        )

        u_emb, i_emb = get_user_item_embeddings(model, u_idx, i_pos_idx)
        alpha_ui = alpha_net(u_emb, i_emb, r_tilde, t_norm, combined_ctx)

        logits_pos = model(u_idx, i_pos_idx, sigmoid=False)
        p_pos = torch.sigmoid(logits_pos)
        loss_pos = adaptive_rev_bce_pos_only(p_pos, r_tilde, alpha_ui)

        neg_items = []
        for u, i_pos in zip(users, items_pos):
            seen = train_items_per_user.get(u, set())
            for _ in range(neg_per_pos):
                j = np.random.randint(0, n_items)
                j_item = idx2item.get(j)
                while j_item is None or j_item in seen or j_item == i_pos:
                    j = np.random.randint(0, n_items)
                    j_item = idx2item.get(j)
                neg_items.append(j)
        i_neg_idx = torch.tensor(neg_items, dtype=torch.long, device=device)
        u_expand = u_idx.repeat_interleave(neg_per_pos)
        logits_neg = model(u_expand, i_neg_idx, sigmoid=False)
        p_neg = torch.sigmoid(logits_neg)
        loss_neg = F.binary_cross_entropy(p_neg, torch.zeros_like(p_neg), reduction="mean")

        loss = loss_pos + loss_neg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def train_epoch_adaptive_bpr(
    model: nn.Module,
    alpha_net: AdaptiveAlphaNet,
    optimizer: torch.optim.Optimizer,
    data: DatasetResult,
    device: torch.device,
    batch_size: int,
    interaction_time: Dict[Tuple[Any, Any], float],
    user_degree_norm: Dict[Any, float],
    item_avg_tensor: torch.Tensor,
) -> float:
    model.train()
    alpha_net.train()
    train_df = data.train_df
    user2idx = data.user2idx
    item2idx = data.item2idx
    n_items = data.n_items
    rev_norm = data.revenue_normalized
    users = train_df["user_id"].unique()
    train_items_per_user = train_df.groupby("user_id")["item_id"].apply(set).to_dict()
    idx2item = {v: k for k, v in item2idx.items()}
    np.random.shuffle(users)

    total_loss = 0.0
    n_batches = 0
    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        u_list, i_list, j_list = [], [], []
        r_pos_list, r_neg_list = [], []
        for u in batch_users:
            seen = train_items_per_user.get(u, set())
            pos_items = list(seen)
            if not pos_items:
                continue
            i_pos = np.random.choice(pos_items)
            for _ in range(20):
                j_idx = np.random.randint(0, n_items)
                j_item = idx2item.get(j_idx)
                if j_item is not None and j_item not in seen:
                    break
            else:
                continue
            u_list.append(u)
            i_list.append(i_pos)
            j_list.append(j_item)
            r_pos_list.append(rev_norm.get(u, {}).get(i_pos, 0.0))
            r_neg_list.append(rev_norm.get(u, {}).get(j_item, 0.0))
        if not u_list:
            continue

        u_idx = torch.tensor([user2idx[u] for u in u_list], dtype=torch.long, device=device)
        i_idx = torch.tensor([item2idx[i] for i in i_list], dtype=torch.long, device=device)
        r_pos_t = torch.tensor(r_pos_list, dtype=torch.float32, device=device)
        r_neg_t = torch.tensor(r_neg_list, dtype=torch.float32, device=device)
        t_norm = torch.tensor(
            [interaction_time.get((u, i), 0.5) for u, i in zip(u_list, i_list)],
            dtype=torch.float32,
            device=device,
        )
        combined_ctx = _context_tensor(
            u_idx, i_idx, u_list, user_degree_norm, item_avg_tensor, device
        )
        u_emb, i_emb = get_user_item_embeddings(model, u_idx, i_idx)
        alpha_ui = alpha_net(u_emb, i_emb, r_pos_t, t_norm, combined_ctx)

        s_pos = model(u_idx, i_idx, sigmoid=False)
        j_idx = torch.tensor([item2idx[j] for j in j_list], dtype=torch.long, device=device)
        s_neg = model(u_idx, j_idx, sigmoid=False)
        diff = s_pos - s_neg
        w = 1.0 + alpha_ui * (r_pos_t - r_neg_t).clamp(min=0.0)
        loss = (w * (-F.logsigmoid(diff))).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def run_training_adaptive(
    model: nn.Module,
    alpha_net: AdaptiveAlphaNet,
    data: DatasetResult,
    device: torch.device,
    max_epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    neg_per_pos: int = 10,
    use_bpr: bool = False,
    early_stop_metric: str = "Revenue@10",
    patience: int = 5,
    k_list: Optional[List[int]] = None,
) -> Tuple[nn.Module, AdaptiveAlphaNet, Dict[str, float], List[Dict]]:
    if k_list is None:
        k_list = [10, 20]

    user_deg_norm = _user_degrees(data.train_df)
    avg = data.item_revenue_avg if data.item_revenue_avg is not None else np.zeros(data.n_items)
    item_avg_tensor = torch.tensor(avg, dtype=torch.float32, device=device)

    t_col, t_min, t_max = _prep_time_bounds(data.train_df)
    time_norm_arr = _row_time_norm(data.train_df, t_col, t_min, t_max)
    interaction_time = _interaction_time_norm(data.train_df)

    params = list(model.parameters()) + list(alpha_net.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    best_metric = -np.inf
    best_model_state: Optional[Dict] = None
    best_alpha_state: Optional[Dict] = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict] = []
    no_improve = 0

    for _epoch in range(max_epochs):
        if use_bpr:
            loss = train_epoch_adaptive_bpr(
                model,
                alpha_net,
                optimizer,
                data,
                device,
                batch_size,
                interaction_time,
                user_deg_norm,
                item_avg_tensor,
            )
        else:
            loss = train_epoch_adaptive_pointwise(
                model,
                alpha_net,
                optimizer,
                data,
                device,
                batch_size,
                neg_per_pos,
                time_norm_arr,
                user_deg_norm,
                item_avg_tensor,
            )
        metrics = evaluate(model, data, k_list, device, use_rwr=False)
        metrics["loss"] = loss
        history.append(metrics)
        current = float(metrics.get(early_stop_metric, 0.0))
        if current > best_metric:
            best_metric = current
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_alpha_state = {k: v.cpu().clone() for k, v in alpha_net.state_dict().items()}
            best_metrics = metrics.copy()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    if best_model_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    if best_alpha_state is not None:
        alpha_net.load_state_dict({k: v.to(device) for k, v in best_alpha_state.items()})
    return model, alpha_net, best_metrics, history

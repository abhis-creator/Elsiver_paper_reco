"""
Training and evaluation loops: NDCG@10/20, Revenue@10/20, RWR (Eq. 3), checkpointing.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_utils import DatasetResult
from losses import BPRLoss, BCEWithLogitsLoss, RevBCELoss, RevBPRLoss
from models import get_device


def get_device_torch() -> torch.device:
    return get_device()


# --- Metrics ---
def ndcg_at_k(
    relevance: np.ndarray,
    k: int,
    graded: bool = True,
) -> float:
    """Compute NDCG@k. relevance: 1d array of relevance (0/1 or revenue) in rank order."""
    relevance = np.asarray(relevance, dtype=np.float64)
    n = min(len(relevance), k)
    if n == 0:
        return 0.0
    dcg = np.sum(relevance[:n] / np.log2(np.arange(2, n + 2)))
    ideal = np.sort(relevance)[::-1]
    ideal = ideal[:k]
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    if idcg <= 0:
        return 0.0
    return float(dcg / idcg)


def revenue_at_k(
    top_k_items: List[Any],
    test_items: set,
    revenue_map: Dict[Any, float],
) -> float:
    """Sum of raw revenue for items in top_k that are in test_items. revenue_map: item_id -> r_ui for this user."""
    return sum(
        revenue_map.get(i, 0.0) for i in top_k_items[: len(top_k_items)]
        if i in test_items
    )


def evaluate(
    model: nn.Module,
    data: DatasetResult,
    k_list: List[int],
    device: torch.device,
    use_rwr: bool = False,
    beta: float = 0.0,
    item_revenue_avg: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    For each test user, score all items (or candidates), get top-K.
    If use_rwr: s' = (1-beta)*s + beta * item_revenue_avg; rank by s'.
    Returns dict with NDCG@k, Revenue@k for each k in k_list, and prediction_time (seconds).
    """
    model.eval()
    user2idx = data.user2idx
    item2idx = data.item2idx
    idx2item = {v: k for k, v in item2idx.items()}
    n_items = data.n_items
    train_df = data.train_df
    test_df = data.test_df
    revenue_map_raw = data.revenue_map
    if item_revenue_avg is None:
        item_revenue_avg = data.item_revenue_avg
    if item_revenue_avg is None:
        item_revenue_avg = np.zeros(n_items)
    test_users = test_df["user_id"].unique()
    train_items_per_user = train_df.groupby("user_id")["item_id"].apply(set).to_dict()
    test_items_per_user = test_df.groupby("user_id")["item_id"].apply(set).to_dict()
    results = {f"NDCG@{k}": [] for k in k_list}
    for k in k_list:
        results[f"Revenue@{k}"] = []
    pred_times: List[float] = []
    with torch.no_grad():
        for u in test_users:
            u_idx = user2idx.get(u)
            if u_idx is None:
                continue
            train_items = train_items_per_user.get(u, set())
            test_items = test_items_per_user.get(u, set())
            if not test_items:
                continue
            seen_idx = [item2idx[i] for i in train_items if i in item2idx]
            candidate_idx = [j for j in range(n_items) if j not in seen_idx]
            if not candidate_idx:
                continue
            u_tensor = torch.tensor([u_idx] * len(candidate_idx), dtype=torch.long, device=device)
            i_tensor = torch.tensor(candidate_idx, dtype=torch.long, device=device)
            t0 = time.perf_counter()
            scores = model(u_tensor, i_tensor, sigmoid=True)
            if use_rwr and beta > 0 and item_revenue_avg is not None:
                r_bar = torch.tensor(
                    item_revenue_avg[candidate_idx],
                    dtype=scores.dtype,
                    device=scores.device,
                )
                scores = (1.0 - beta) * scores + beta * r_bar
            t1 = time.perf_counter()
            pred_times.append(t1 - t0)
            scores_np = scores.cpu().numpy()
            top_positions = np.argsort(-scores_np)
            top_item_idx = [candidate_idx[p] for p in top_positions]
            top_item_ids = [idx2item[j] for j in top_item_idx]
            rev_map_u = revenue_map_raw.get(u, {})
            for k in k_list:
                top_k = top_item_ids[:k]
                rel = [1.0 if i in test_items else 0.0 for i in top_k]
                results[f"NDCG@{k}"].append(ndcg_at_k(rel, k, graded=False))
                results[f"Revenue@{k}"].append(
                    revenue_at_k(top_k, test_items, rev_map_u)
                )
    out = {}
    for k in k_list:
        if results[f"NDCG@{k}"]:
            out[f"NDCG@{k}"] = float(np.mean(results[f"NDCG@{k}"]))
        else:
            out[f"NDCG@{k}"] = 0.0
        if results[f"Revenue@{k}"]:
            out[f"Revenue@{k}"] = float(np.mean(results[f"Revenue@{k}"]))
        else:
            out[f"Revenue@{k}"] = 0.0
    out["prediction_time"] = float(np.mean(pred_times)) if pred_times else 0.0
    return out


def train_epoch_pointwise(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data: DatasetResult,
    device: torch.device,
    batch_size: int,
    neg_per_pos: int,
    use_rev_bce: bool,
    alpha: float,
    rev_bce_fn: Optional[RevBCELoss] = None,
) -> float:
    """One epoch: sample (user, item_pos) + neg_per_pos negatives; BCE or RevBCE."""
    model.train()
    train_df = data.train_df
    user2idx = data.user2idx
    item2idx = data.item2idx
    n_items = data.n_items
    rev_norm = data.revenue_normalized
    total_loss = 0.0
    n_batches = 0
    rows = train_df[["user_id", "item_id"]].values
    np.random.shuffle(rows)
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        users = [r[0] for r in batch_rows]
        items_pos = [r[1] for r in batch_rows]
        u_idx = torch.tensor([user2idx[u] for u in users], dtype=torch.long, device=device)
        i_pos_idx = torch.tensor([item2idx[i] for i in items_pos], dtype=torch.long, device=device)
        train_items_per_user = train_df.groupby("user_id")["item_id"].apply(set).to_dict()
        idx2item = {v: k for k, v in item2idx.items()}
        neg_items = []
        r_tilde_pos_list = [rev_norm.get(u, {}).get(i_pos, 0.0) for u, i_pos in zip(users, items_pos)]
        for u, i_pos in zip(users, items_pos):
            seen = train_items_per_user.get(u, set())
            for _ in range(neg_per_pos):
                j_idx = np.random.randint(0, n_items)
                j_item = idx2item.get(j_idx)
                while j_item is None or j_item in seen or j_item == i_pos:
                    j_idx = np.random.randint(0, n_items)
                    j_item = idx2item.get(j_idx)
                neg_items.append(j_idx)
        i_neg_idx = torch.tensor(neg_items, dtype=torch.long, device=device)
        r_tilde_pos = torch.tensor(r_tilde_pos_list, dtype=torch.float32, device=device)
        u_expand = u_idx.repeat_interleave(neg_per_pos)
        logits_pos = model(u_idx, i_pos_idx, sigmoid=False)
        logits_neg = model(u_expand, i_neg_idx, sigmoid=False)
        p_pos = torch.sigmoid(logits_pos)
        p_neg = torch.sigmoid(logits_neg)
        targets_pos = torch.ones_like(p_pos, device=device)
        targets_neg = torch.zeros_like(p_neg, device=device)
        if use_rev_bce and rev_bce_fn is not None:
            loss_pos = rev_bce_fn(p_pos, targets_pos, r_tilde_pos, alpha=alpha)
            loss_neg = rev_bce_fn(p_neg, targets_neg, torch.zeros_like(p_neg, device=device), alpha=alpha)
            loss = loss_pos + loss_neg
        else:
            loss = F.binary_cross_entropy(p_pos, targets_pos) + F.binary_cross_entropy(p_neg, targets_neg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def train_epoch_bpr(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data: DatasetResult,
    device: torch.device,
    batch_size: int,
    use_rev_bpr: bool,
    alpha: float,
    rev_bpr_fn: Optional[RevBPRLoss] = None,
) -> float:
    """One epoch BPR: sample (u, i, j) with i positive, j negative."""
    model.train()
    train_df = data.train_df
    user2idx = data.user2idx
    item2idx = data.item2idx
    n_items = data.n_items
    rev_norm = data.revenue_normalized
    total_loss = 0.0
    n_batches = 0
    users = train_df["user_id"].unique()
    train_items_per_user = train_df.groupby("user_id")["item_id"].apply(set).to_dict()
    idx2item = {v: k for k, v in item2idx.items()}
    np.random.shuffle(users)
    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        u_list, i_list, j_list = [], [], []
        r_pos_list, r_neg_list = [], []
        for u in batch_users:
            seen = train_items_per_user.get(u, set())
            pos_items = list(seen)
            if not pos_items:
                continue
            i = np.random.choice(pos_items)
            for _ in range(20):
                j_idx = np.random.randint(0, n_items)
                j_item = idx2item.get(j_idx)
                if j_item is not None and j_item not in seen:
                    break
            else:
                continue
            u_list.append(u)
            i_list.append(i)
            j_list.append(j_item)
            r_pos_list.append(rev_norm.get(u, {}).get(i, 0.0))
            r_neg_list.append(rev_norm.get(u, {}).get(j_item, 0.0))
        if not u_list:
            continue
        u_idx = torch.tensor([user2idx[u] for u in u_list], dtype=torch.long, device=device)
        i_idx = torch.tensor([item2idx[i] for i in i_list], dtype=torch.long, device=device)
        j_idx = torch.tensor([item2idx[j] for j in j_list], dtype=torch.long, device=device)
        r_pos_t = torch.tensor(r_pos_list, dtype=torch.float32, device=device)
        r_neg_t = torch.tensor(r_neg_list, dtype=torch.float32, device=device)
        s_pos = model(u_idx, i_idx, sigmoid=False)
        s_neg = model(u_idx, j_idx, sigmoid=False)
        if use_rev_bpr and rev_bpr_fn is not None:
            loss = rev_bpr_fn(s_pos, s_neg, r_pos_t, r_neg_t, alpha=alpha)
        else:
            loss = -F.logsigmoid(s_pos - s_neg).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def run_training(
    model: nn.Module,
    data: DatasetResult,
    device: torch.device,
    max_epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    neg_per_pos: int = 10,
    use_rev_loss: bool = False,
    alpha: float = 0.0,
    use_bpr: bool = False,
    early_stop_metric: str = "Revenue@10",
    patience: int = 5,
    k_list: List[int] = None,
) -> Tuple[nn.Module, Dict[str, float], List[Dict]]:
    """Train with early stopping; return best model, best metrics, and history."""
    if k_list is None:
        k_list = [10, 20]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rev_bce = RevBCELoss(alpha=alpha) if use_rev_loss and not use_bpr else None
    rev_bpr = RevBPRLoss(alpha=alpha) if use_rev_loss and use_bpr else None
    best_metric = -np.inf
    best_state = None
    best_metrics = {}
    history = []
    no_improve = 0
    for epoch in range(max_epochs):
        if use_bpr:
            loss = train_epoch_bpr(
                model, optimizer, data, device, batch_size,
                use_rev_bpr=use_rev_loss, alpha=alpha, rev_bpr_fn=rev_bpr,
            )
        else:
            loss = train_epoch_pointwise(
                model, optimizer, data, device, batch_size, neg_per_pos,
                use_rev_bce=use_rev_loss, alpha=alpha, rev_bce_fn=rev_bce,
            )
        metrics = evaluate(model, data, k_list, device, use_rwr=False)
        metrics["loss"] = loss
        history.append(metrics)
        current = metrics.get(early_stop_metric, 0.0)
        if current > best_metric:
            best_metric = current
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = metrics.copy()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        for k, v in model.state_dict().items():
            v.copy_(best_state[k].to(device))
    return model, best_metrics, history


def save_checkpoint(
    model: nn.Module,
    path: str,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model state dict and optional config to .pth."""
    payload = {"state_dict": model.state_dict(), **(extra or {})}
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    device: torch.device,
) -> Tuple[Dict, Dict]:
    """Load .pth; return state_dict and extra config."""
    payload = torch.load(path, map_location=device)
    state = payload.get("state_dict", payload)
    extra = {k: v for k, v in payload.items() if k != "state_dict"}
    return state, extra

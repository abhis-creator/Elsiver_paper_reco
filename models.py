"""
MF (Matrix Factorization), NCF (He et al. 2017), and Hybrid (MF + TF-IDF) models.
Device-agnostic: cuda, mps, cpu.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device() -> torch.device:
    """Return torch device: cuda, mps, or cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --- Matrix Factorization ---
class MF(nn.Module):
    """Matrix Factorization: s_ui = p_u^T q_i, hat_y = sigma(s_ui)."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        dim: int = 64,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        self._device = device or get_device()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        self.to(self._device)

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        sigmoid: bool = True,
    ) -> torch.Tensor:
        """Scores of shape (batch,). If sigmoid=True return probabilities; else raw scores."""
        u = self.user_emb(user_ids.to(self._device))
        i = self.item_emb(item_ids.to(self._device))
        s = (u * i).sum(dim=1)
        if sigmoid:
            return torch.sigmoid(s)
        return s


# --- NCF (He et al. 2017): GMF + MLP -> concat -> FC -> sigmoid ---
class NCF(nn.Module):
    """Neural Collaborative Filtering: GMF branch + MLP branch, then concat and final FC."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        dim: int = 64,
        mlp_layers: Optional[list] = None,
        dropout: float = 0.2,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        self._device = device or get_device()
        if mlp_layers is None:
            mlp_layers = [dim * 2, dim, dim // 2]
        self.user_emb_gmf = nn.Embedding(n_users, dim)
        self.item_emb_gmf = nn.Embedding(n_items, dim)
        self.user_emb_mlp = nn.Embedding(n_users, dim)
        self.item_emb_mlp = nn.Embedding(n_items, dim)
        nn.init.xavier_uniform_(self.user_emb_gmf.weight)
        nn.init.xavier_uniform_(self.item_emb_gmf.weight)
        nn.init.xavier_uniform_(self.user_emb_mlp.weight)
        nn.init.xavier_uniform_(self.item_emb_mlp.weight)
        layers = []
        in_sz = dim * 2
        for h in mlp_layers:
            layers.extend([
                nn.Linear(in_sz, h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_sz = h
        self.mlp = nn.Sequential(*layers)
        self.fc_out = nn.Linear(dim + in_sz, 1)
        self.dropout = nn.Dropout(dropout)
        self.to(self._device)

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        sigmoid: bool = True,
    ) -> torch.Tensor:
        user_ids = user_ids.to(self._device)
        item_ids = item_ids.to(self._device)
        gmf_u = self.user_emb_gmf(user_ids)
        gmf_i = self.item_emb_gmf(item_ids)
        gmf = gmf_u * gmf_i
        mlp_u = self.user_emb_mlp(user_ids)
        mlp_i = self.item_emb_mlp(item_ids)
        mlp_in = torch.cat([mlp_u, mlp_i], dim=1)
        mlp_out = self.mlp(mlp_in)
        out = torch.cat([gmf, mlp_out], dim=1)
        s = self.fc_out(out).squeeze(1)
        if sigmoid:
            return torch.sigmoid(s)
        return s


# --- Hybrid: (1 - lambda) * s_MF + lambda * s_CB ---
class Hybrid(nn.Module):
    """
    s_HYB = (1 - lambda) * s_MF + lambda * s_CB.
    Content score = cosine(c_u, t_i). User profile c_u and item TF-IDF t_i
    are provided as precomputed tensors or matrices.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        dim: int = 64,
        lambda_cb: float = 0.5,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.mf = MF(n_users, n_items, dim=dim, device=device)
        self.lambda_cb = lambda_cb
        self._device = device or get_device()
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        # Precomputed content: user_profiles (n_users, feat_dim), item_tfidf (n_items, feat_dim)
        self.register_buffer("_user_profiles", None)
        self.register_buffer("_item_tfidf", None)
        self._feat_dim: Optional[int] = None

    def set_content_features(
        self,
        user_profiles: torch.Tensor,
        item_tfidf: torch.Tensor,
    ) -> None:
        """Set user profiles (n_users, feat_dim) and item TF-IDF (n_items, feat_dim)."""
        self._user_profiles = user_profiles.to(self._device)
        self._item_tfidf = item_tfidf.to(self._device)
        self._feat_dim = user_profiles.shape[1]

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        sigmoid: bool = True,
    ) -> torch.Tensor:
        user_ids = user_ids.to(self._device)
        item_ids = item_ids.to(self._device)
        s_mf = self.mf(user_ids, item_ids, sigmoid=False)
        if self._user_profiles is not None and self._item_tfidf is not None:
            cu = F.normalize(self._user_profiles[user_ids], p=2, dim=1)
            ti = F.normalize(self._item_tfidf[item_ids], p=2, dim=1)
            s_cb = (cu * ti).sum(dim=1)
            s_hyb = (1.0 - self.lambda_cb) * s_mf + self.lambda_cb * s_cb
        else:
            s_hyb = s_mf
        if sigmoid:
            return torch.sigmoid(s_hyb)
        return s_hyb


def build_hybrid_content(
    train_df,
    user2idx: dict,
    item2idx: dict,
    text_col: Optional[str] = None,
    item_id_col: str = "item_id",
    user_id_col: str = "user_id",
) -> tuple:
    """
    Build user profiles and item TF-IDF from train_df.
    If text_col is None, no text; return zeros (Hybrid falls back to MF).
    Returns (user_profiles tensor, item_tfidf tensor) on CPU for later .to(device).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    n_users = len(user2idx)
    n_items = len(item2idx)
    if text_col is None or text_col not in train_df.columns:
        return (
            torch.zeros(n_users, 1),
            torch.zeros(n_items, 1),
        )
    # Item TF-IDF from item text (aggregate per item if multiple rows)
    item_texts = (
        train_df.groupby(item_id_col)[text_col]
        .apply(lambda x: " ".join(x.astype(str).fillna("")))
        .to_dict()
    )
    items = sorted(item2idx.keys(), key=lambda x: item2idx[x])
    texts = [item_texts.get(i, "") for i in items]
    vec = TfidfVectorizer(max_features=256, min_df=1, stop_words="english")
    try:
        item_mat = vec.fit_transform(texts)
    except Exception:
        return torch.zeros(n_users, 1), torch.zeros(n_items, 1)
    item_tfidf = torch.from_numpy(item_mat.toarray()).float()
    # User profile: average of item TF-IDF for items they interacted with
    user_profiles = torch.zeros(n_users, item_tfidf.shape[1])
    for u, idx in user2idx.items():
        items_u = train_df[train_df[user_id_col] == u][item_id_col].unique()
        if len(items_u) > 0:
            item_indices = [item2idx.get(i) for i in items_u if i in item2idx]
            if item_indices:
                user_profiles[idx] = item_tfidf[item_indices].mean(dim=0)
    return user_profiles, item_tfidf

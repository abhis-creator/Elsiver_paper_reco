"""
Maps contextual features to per-instance revenue weight alpha_ui (scaled, non-negative).

Aligned with Sec. Adaptive Dynamic Revenue-Aware Optimization in the manuscript:
alpha_ui is learned from user/item signals, temporal features, value/proxy, and
item-level aggregate revenue (business context).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AdaptiveAlphaNet(nn.Module):
    """
    alpha_ui = alpha_max * sigmoid(MLP(phi)), where phi concatenates selectable blocks.
    Ablations: zero-out blocks via flags instead of changing tensor shapes (stable layers).
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 64,
        alpha_max: float = 1.5,
        use_user_emb: bool = True,
        use_item_emb: bool = True,
        use_temporal: bool = True,
        use_context: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_user_emb = use_user_emb
        self.use_item_emb = use_item_emb
        self.use_temporal = use_temporal
        self.use_context = use_context
        self.alpha_max = float(alpha_max)
        du = embed_dim if use_user_emb else 0
        di = embed_dim if use_item_emb else 0
        extra = int(use_temporal) + int(use_context) + 1  # + normalized r_ui
        in_dim = du + di + extra
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor,
        r_tilde: torch.Tensor,
        t_norm: torch.Tensor,
        item_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """
        user_emb, item_emb: (B, embed_dim)
        r_tilde, t_norm, item_ctx: (B,) in [0,1] ideally
        Returns alpha_ui (B,) in [0, alpha_max].
        """
        chunks = []
        if self.use_user_emb:
            chunks.append(user_emb)
        if self.use_item_emb:
            chunks.append(item_emb)
        chunks.append(r_tilde.unsqueeze(1))
        if self.use_temporal:
            chunks.append(t_norm.unsqueeze(1))
        if self.use_context:
            chunks.append(item_ctx.unsqueeze(1))
        x = torch.cat(chunks, dim=1)
        logit = self.mlp(x).squeeze(1)
        return self.alpha_max * torch.sigmoid(logit)

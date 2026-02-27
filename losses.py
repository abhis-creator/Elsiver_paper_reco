"""
Revenue-aware losses: RevBCELoss (Eq. 1) and RevBPRLoss (Eq. 2).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevBCELoss(nn.Module):
    """
    Revenue-aware BCE (Eq. 1):
    L_Rev = (1/|S|) sum [ -y*log(p) - (1-y)*log(1-p) - alpha * y * r_tilde * log(p) ] + Omega
    Only the extra term -alpha * y * r_tilde * log(p) for positives.
    """

    def __init__(self, alpha: float = 0.0):
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        logits_or_probs: torch.Tensor,
        targets: torch.Tensor,
        r_tilde: torch.Tensor,
        alpha: float | None = None,
    ) -> torch.Tensor:
        """
        logits_or_probs: (batch,) predicted probabilities (or logits; we use as probs).
        targets: (batch,) binary 0/1.
        r_tilde: (batch,) normalized revenue per sample.
        alpha: override instance alpha if provided.
        """
        a = alpha if alpha is not None else self.alpha
        p = logits_or_probs.clamp(1e-7, 1.0 - 1e-7)
        y = targets
        bce_per_sample = -(y * p.log() + (1 - y) * (1 - p).log())
        rev_term = -a * y * r_tilde * p.log()
        loss = (bce_per_sample + rev_term).mean()
        return loss


class RevBPRLoss(nn.Module):
    """
    Revenue-weighted BPR (Eq. 2):
    L_RevBPR = -(1/|S'|) sum w_uij * log sigma(s_ui - s_uj), w_uij = 1 + alpha * max(0, r_tilde_ui - r_tilde_uj).
    """

    def __init__(self, alpha: float = 0.0):
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        r_tilde_pos: torch.Tensor,
        r_tilde_neg: torch.Tensor,
        alpha: float | None = None,
    ) -> torch.Tensor:
        """
        pos_scores: (batch,) scores for positive items.
        neg_scores: (batch,) scores for negative items.
        r_tilde_pos, r_tilde_neg: (batch,) normalized revenues for pos/neg items.
        """
        a = alpha if alpha is not None else self.alpha
        diff = pos_scores - neg_scores
        w = 1.0 + a * (r_tilde_pos - r_tilde_neg).clamp(min=0.0)
        bpr_per_sample = -F.logsigmoid(diff)
        loss = (w * bpr_per_sample).mean()
        return loss


class BCEWithLogitsLoss(nn.Module):
    """Standard BCE for pointwise training (for Base algorithm)."""

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets.float())


class BPRLoss(nn.Module):
    """Standard BPR: -log sigma(s_ui - s_uj)."""

    def forward(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
    ) -> torch.Tensor:
        return -F.logsigmoid(pos_scores - neg_scores).mean()

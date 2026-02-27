"""
Load trained .pth weights and measure inference latency on CPU (mean/std per user).
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from models import MF, NCF, Hybrid, get_device


def load_model_from_checkpoint(
    path: str,
    model_type: str = "MF",
    n_users: Optional[int] = None,
    n_items: Optional[int] = None,
    dim: int = 64,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    """Load state dict into a new model. Expects checkpoint to contain state_dict and optionally n_users, n_items, dim, model_type."""
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    if n_users is None:
        n_users = payload.get("n_users")
    if n_items is None:
        n_items = payload.get("n_items")
    if n_users is None or n_items is None:
        raise ValueError("Provide n_users and n_items or save them in checkpoint")
    dim = payload.get("dim", dim)
    model_type = payload.get("model_type", model_type)
    dev = device or torch.device("cpu")
    if model_type == "MF":
        model = MF(n_users, n_items, dim=dim, device=dev)
    elif model_type == "NCF":
        model = NCF(n_users, n_items, dim=dim, device=dev)
    elif model_type == "Hybrid":
        model = Hybrid(n_users, n_items, dim=dim, device=dev)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def measure_latency(
    model: torch.nn.Module,
    n_users: int,
    n_items: int,
    n_candidates: Optional[int] = None,
    n_repeats: int = 5,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """
    For each user, run inference for a set of items (all or n_candidates);
    use time.perf_counter(); repeat n_repeats per user.
    Return mean and std of latency per user (then aggregate: mean over users of per-user mean, mean over users of per-user std).
    """
    model.eval()
    model.to(device)
    if n_candidates is None:
        n_candidates = min(n_items, 1000)
    candidate_items = torch.arange(n_candidates, dtype=torch.long, device=device)
    user_ids = torch.arange(n_users, dtype=torch.long, device=device)
    per_user_means: list = []
    per_user_stds: list = []
    with torch.no_grad():
        for u in range(n_users):
            u_tensor = user_ids[u : u + 1].expand(n_candidates)
            times = []
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                _ = model(u_tensor, candidate_items, sigmoid=True)
                t1 = time.perf_counter()
                times.append(t1 - t0)
            per_user_means.append(np.mean(times))
            per_user_stds.append(np.std(times))
    return {
        "latency_mean_sec": float(np.mean(per_user_means)),
        "latency_std_sec": float(np.mean(per_user_stds)),
        "latency_per_user_mean_sec": float(np.mean(per_user_means)),
        "latency_per_user_std_sec": float(np.mean(per_user_stds)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to .pth file")
    parser.add_argument("--model-type", default="MF", choices=["MF", "NCF", "Hybrid"])
    parser.add_argument("--n-users", type=int, required=True)
    parser.add_argument("--n-items", type=int, required=True)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--n-candidates", type=int, default=None)
    parser.add_argument("--n-repeats", type=int, default=5)
    args = parser.parse_args()
    model = load_model_from_checkpoint(
        args.checkpoint,
        model_type=args.model_type,
        n_users=args.n_users,
        n_items=args.n_items,
        dim=args.dim,
        device=torch.device("cpu"),
    )
    stats = measure_latency(
        model,
        args.n_users,
        args.n_items,
        n_candidates=args.n_candidates,
        n_repeats=args.n_repeats,
        device=torch.device("cpu"),
    )
    print("Latency (CPU):")
    print(f"  Mean per user (sec): {stats['latency_mean_sec']:.6f}")
    print(f"  Std  per user (sec): {stats['latency_std_sec']:.6f}")


if __name__ == "__main__":
    main()

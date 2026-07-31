"""
ACP-R: adaptive contextual profit-aware training for MF, NCF, Hybrid, and BPR.

Uses the same data paths as main_colab.py. Outputs per-run CSV; use merge_results.py
to combine all acpr_*.csv files (legacy phase2_*.csv are also accepted).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import evaluate, run_training
from main_colab import get_data_dir, get_output_dir, load_dataset, maybe_mount_drive
from models import get_device
from acpr.adaptive_net import AdaptiveAlphaNet
from acpr.adaptive_train import run_training_adaptive
from acpr.model_utils import (
    ALL_MODELS,
    EMBED_DIM,
    build_acpr_model,
    is_bpr_model,
    variant_labels,
)

K_LIST = [10, 20]


def _ablation_tag(args: argparse.Namespace) -> str:
    if args.no_temporal:
        return "no_temporal"
    if args.no_user_emb:
        return "no_user"
    if args.no_item_emb:
        return "no_item"
    if args.no_context:
        return "no_context"
    return "full"


def _out_path(out_dir: str, dataset: str, model: str, ablation: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    return os.path.join(out_dir, f"acpr_{dataset}_{model}_{ablation}.csv")


def _metrics_row(
    dataset: str,
    model: str,
    variant: str,
    m: Dict[str, float],
    ablation: str,
) -> Dict[str, Any]:
    return {
        "dataset": dataset,
        "model": model,
        "ablation": ablation,
        "variant": variant,
        "NDCG@10": m.get("NDCG@10"),
        "NDCG@20": m.get("NDCG@20"),
        "Revenue@10": m.get("Revenue@10"),
        "Revenue@20": m.get("Revenue@20"),
        "prediction_time": m.get("prediction_time"),
    }


def run_one_model(
    dataset_name: str,
    model_name: str,
    data,
    device,
    args: argparse.Namespace,
    ablation: str,
    skip_base_fixed: bool = False,
) -> List[Dict[str, Any]]:
    """Train Base, fixed RevLoss, and ACP-R for one model family."""
    use_bpr = is_bpr_model(model_name)
    ablated = ablation != "full"
    base_lbl, fixed_lbl, adapt_lbl = variant_labels(model_name, ablated=ablated)
    rows: List[Dict[str, Any]] = []

    adaptive_cfg = {
        "hidden_dim": args.hidden_dim,
        "alpha_max": args.alpha_max,
        "use_user_emb": not args.no_user_emb,
        "use_item_emb": not args.no_item_emb,
        "use_temporal": not args.no_temporal,
        "use_context": not args.no_context,
    }

    if not skip_base_fixed:
        model_base = build_acpr_model(model_name, data, dim=EMBED_DIM, device=device)
        model_base, _, _ = run_training(
            model_base,
            data,
            device,
            max_epochs=args.max_epochs,
            patience=args.patience,
            use_rev_loss=False,
            alpha=0.0,
            use_bpr=use_bpr,
            early_stop_metric="Revenue@10",
            k_list=K_LIST,
        )
        rows.append(
            _metrics_row(
                dataset_name,
                model_name,
                base_lbl,
                evaluate(model_base, data, K_LIST, device),
                ablation,
            )
        )

        model_fix = build_acpr_model(model_name, data, dim=EMBED_DIM, device=device)
        model_fix, _, _ = run_training(
            model_fix,
            data,
            device,
            max_epochs=args.max_epochs,
            patience=args.patience,
            use_rev_loss=True,
            alpha=args.fixed_alpha,
            use_bpr=use_bpr,
            early_stop_metric="Revenue@10",
            k_list=K_LIST,
        )
        rows.append(
            _metrics_row(
                dataset_name,
                model_name,
                fixed_lbl,
                evaluate(model_fix, data, K_LIST, device),
                ablation,
            )
        )

    model_adapt = build_acpr_model(model_name, data, dim=EMBED_DIM, device=device)
    alpha_net = AdaptiveAlphaNet(
        embed_dim=EMBED_DIM,
        hidden_dim=adaptive_cfg["hidden_dim"],
        alpha_max=adaptive_cfg["alpha_max"],
        use_user_emb=adaptive_cfg["use_user_emb"],
        use_item_emb=adaptive_cfg["use_item_emb"],
        use_temporal=adaptive_cfg["use_temporal"],
        use_context=adaptive_cfg["use_context"],
    ).to(device)
    model_adapt, _, _, _ = run_training_adaptive(
        model_adapt,
        alpha_net,
        data,
        device,
        max_epochs=args.max_epochs,
        batch_size=256,
        lr=1e-3,
        neg_per_pos=10,
        use_bpr=use_bpr,
        early_stop_metric="Revenue@10",
        patience=args.patience,
        k_list=K_LIST,
    )
    rows.append(
        _metrics_row(
            dataset_name,
            model_name,
            adapt_lbl,
            evaluate(model_adapt, data, K_LIST, device),
            ablation,
        )
    )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="ACP-R: adaptive contextual profit-aware training (all model families)"
    )
    parser.add_argument("--dataset", choices=["uci", "amazon", "retailrocket"], default="uci")
    parser.add_argument(
        "--model",
        choices=list(ALL_MODELS),
        default="MF",
        help="Model family (use --all-models to run every family)",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run MF, NCF, Hybrid, and BPR in one invocation",
    )
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--fixed-alpha", type=float, default=0.5)
    parser.add_argument("--alpha-max", type=float, default=1.5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--no-temporal", action="store_true")
    parser.add_argument("--no-user-emb", action="store_true")
    parser.add_argument("--no-item-emb", action="store_true")
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument(
        "--adaptive-only",
        action="store_true",
        help="Skip Base and fixed-Rev baselines (faster ablation reruns)",
    )
    parser.add_argument("--out-csv", type=str, default=None)
    parser.add_argument(
        "--merge-after",
        action="store_true",
        help="Run merge_results.py after saving this CSV",
    )
    args = parser.parse_args()

    base = maybe_mount_drive()
    data_dir = get_data_dir(base)
    out_dir = get_output_dir(base)
    os.makedirs(out_dir, exist_ok=True)

    device = get_device()
    data = load_dataset(args.dataset, data_dir)
    if data is None:
        print(f"No dataset found for {args.dataset} under {data_dir}")
        sys.exit(1)

    ablation = _ablation_tag(args)
    models = list(ALL_MODELS) if args.all_models else [args.model]
    skip_base_fixed = args.adaptive_only or ablation != "full"

    all_rows: List[Dict[str, Any]] = []
    for model_name in models:
        print(f"=== {args.dataset} / {model_name} / {ablation} ===")
        all_rows.extend(
            run_one_model(
                args.dataset,
                model_name,
                data,
                device,
                args,
                ablation,
                skip_base_fixed=skip_base_fixed,
            )
        )

    df = pd.DataFrame(all_rows)
    if len(models) == 1 and not args.all_models:
        csv_path = _out_path(out_dir, args.dataset, models[0], ablation, args.out_csv)
    else:
        csv_path = args.out_csv or os.path.join(
            out_dir, f"acpr_{args.dataset}_allmodels_{ablation}.csv"
        )
    df.to_csv(csv_path, index=False)
    print(df.to_string(index=False))
    print(f"Saved {csv_path}")

    if args.merge_after:
        from acpr.merge_results import main as merge_main

        sys.argv = ["merge_results.py", "--results-dir", out_dir]
        merge_main()


if __name__ == "__main__":
    main()

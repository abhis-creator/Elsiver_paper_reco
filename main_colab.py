"""
Master script: mount Google Drive (on Colab), grid search over alpha and beta,
four algorithms per model (Base, RevLoss, PostRev, RevLoss+PostRev).
Output: results_summary.csv and results.tex (elsarticle/booktabs/multirow compatible).
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
import torch

from data_utils import DatasetResult, load_amazon, load_retail_rocket, load_uci_online_retail
from engine import evaluate, run_training, save_checkpoint
from models import MF, NCF, Hybrid, build_hybrid_content, get_device


# --- Colab / paths ---
def is_colab() -> bool:
    return "google.colab" in sys.modules


def maybe_mount_drive() -> str:
    """Mount Google Drive if on Colab; return base data path."""
    if is_colab():
        try:
            from google.colab import drive

            drive.mount("/content/drive")
            return "/content/drive/MyDrive"
        except Exception:
            return "/content"
    return os.path.expanduser("~")


def get_data_dir(base: Optional[str] = None) -> str:
    """When not on Colab, use project data/ under cwd so local runs find downloaded data."""
    if not is_colab():
        return os.path.join(os.getcwd(), "data")
    if base is None:
        base = maybe_mount_drive()
    return os.path.join(base, "data")


def get_output_dir(base: Optional[str] = None) -> str:
    """When not on Colab, use current working directory so results land in project."""
    if not is_colab():
        return os.getcwd()
    if base is None:
        base = maybe_mount_drive()
    return os.path.join(base, "results")


# --- Algorithm variants (paper Sec. 5.1) ---
ALGORITHMS = ["Base", "RevLoss", "PostRev", "RevLoss+PostRev"]
MODELS = ["MF", "NCF", "Hybrid", "BPR"]
K_LIST = [10, 20]


def load_dataset(name: str, data_dir: str) -> Optional[DatasetResult]:
    """Load one of: uci, amazon, retailrocket."""
    if name == "uci":
        path = os.path.join(data_dir, "Online_Retail.csv")
        if not os.path.isfile(path):
            path = os.path.join(data_dir, "Online Retail.csv")
        if not os.path.isfile(path):
            path = os.path.join(data_dir, "online_retail.xlsx")
        if os.path.isfile(path):
            return load_uci_online_retail(path)
        return None
    if name == "amazon":
        rev_path = os.path.join(data_dir, "reviews.csv")
        meta_path = os.path.join(data_dir, "metadata.csv")
        if os.path.isfile(rev_path):
            return load_amazon(rev_path, metadata_path=meta_path if os.path.isfile(meta_path) else None)
        return None
    if name == "retailrocket":
        for sub in ("archive(3)", "archive (3)", ""):
            path = os.path.join(data_dir, sub, "events.csv") if sub else os.path.join(data_dir, "events.csv")
            if os.path.isfile(path):
                return load_retail_rocket(path)
        return None
    return None


def build_model(
    model_name: str,
    data: DatasetResult,
    dim: int = 64,
    lambda_cb: float = 0.5,
    device: torch.device = None,
) -> torch.nn.Module:
    dev = device or get_device()
    if model_name == "MF":
        return MF(data.n_users, data.n_items, dim=dim, device=dev)
    if model_name == "NCF":
        return NCF(data.n_users, data.n_items, dim=dim, device=dev)
    if model_name == "Hybrid":
        model = Hybrid(data.n_users, data.n_items, dim=dim, lambda_cb=lambda_cb, device=dev)
        up, it = build_hybrid_content(
            data.train_df,
            data.user2idx,
            data.item2idx,
            text_col=None,
        )
        model.set_content_features(up, it)
        return model
    if model_name == "BPR":
        return MF(data.n_users, data.n_items, dim=dim, device=dev)
    raise ValueError(model_name)


def run_one_config(
    dataset_name: str,
    data: DatasetResult,
    model_name: str,
    algorithm: str,
    alpha: float,
    beta: float,
    dim: int = 64,
    max_epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 5,
    lambda_cb: float = 0.5,
    device: torch.device = None,
) -> Dict[str, Any]:
    """Train (if needed) and evaluate for one (dataset, model, algorithm, alpha, beta)."""
    dev = device or get_device()
    use_rev_loss = algorithm in ("RevLoss", "RevLoss+PostRev")
    use_rwr = algorithm in ("PostRev", "RevLoss+PostRev")
    use_bpr = model_name == "BPR"
    model = build_model(model_name, data, dim=dim, lambda_cb=lambda_cb, device=dev)
    # Train
    model, best_metrics, _ = run_training(
        model,
        data,
        dev,
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
        neg_per_pos=10,
        use_rev_loss=use_rev_loss,
        alpha=alpha,
        use_bpr=use_bpr,
        early_stop_metric="Revenue@10",
        patience=patience,
        k_list=K_LIST,
    )
    # Eval without RWR (for Base and RevLoss we already have metrics; for PostRev/RevLoss+PostRev we need both)
    metrics_no_rwr = evaluate(
        model, data, K_LIST, dev,
        use_rwr=False,
    )
    metrics_rwr = evaluate(
        model, data, K_LIST, dev,
        use_rwr=use_rwr, beta=beta,
        item_revenue_avg=data.item_revenue_avg,
    ) if use_rwr else metrics_no_rwr
    row = {
        "dataset": dataset_name,
        "model": model_name,
        "algorithm": algorithm,
        "alpha": alpha,
        "beta": beta,
        "NDCG@10": metrics_rwr["NDCG@10"],
        "NDCG@20": metrics_rwr["NDCG@20"],
        "Revenue@10": metrics_rwr["Revenue@10"],
        "Revenue@20": metrics_rwr["Revenue@20"],
        "prediction_time": metrics_rwr["prediction_time"],
    }
    return row


def grid_search(
    dataset_name: str,
    data: DatasetResult,
    alphas: List[float] = (0.0, 0.5, 1.0),
    betas: List[float] = (0.0, 0.3, 0.5),
    models: Optional[List[str]] = None,
    device: torch.device = None,
    max_epochs: int = 50,
    patience: int = 5,
) -> pd.DataFrame:
    """Run grid: for each model × algorithm, pick alpha/beta by algorithm (Base: 0,0; RevLoss: first alpha,0; PostRev: 0,first beta; RevLoss+PostRev: first alpha, first beta)."""
    if models is None:
        models = MODELS
    dev = device or get_device()
    alpha_rev = alphas[1] if len(alphas) > 1 else 0.5
    beta_rwr = betas[1] if len(betas) > 1 else 0.3
    rows = []
    for model_name in models:
        for algorithm in ALGORITHMS:
            if algorithm == "Base":
                alpha, beta = 0.0, 0.0
            elif algorithm == "RevLoss":
                alpha, beta = alpha_rev, 0.0
            elif algorithm == "PostRev":
                alpha, beta = 0.0, beta_rwr
            else:
                alpha, beta = alpha_rev, beta_rwr
            try:
                row = run_one_config(
                    dataset_name,
                    data,
                    model_name,
                    algorithm,
                    alpha=alpha,
                    beta=beta,
                    max_epochs=max_epochs,
                    patience=patience,
                    device=dev,
                )
                rows.append(row)
            except Exception as e:
                rows.append({
                    "dataset": dataset_name,
                    "model": model_name,
                    "algorithm": algorithm,
                    "alpha": alpha,
                    "beta": beta,
                    "NDCG@10": None,
                    "NDCG@20": None,
                    "Revenue@10": None,
                    "Revenue@20": None,
                    "prediction_time": None,
                    "error": str(e),
                })
    return pd.DataFrame(rows)


def results_to_tex(df: pd.DataFrame, path: str) -> None:
    """Write LaTeX table: rows = Model × Algorithm, columns = NDCG@10, NDCG@20, Revenue@10, Revenue@20, Time. booktabs + multirow compatible."""
    # Pivot or format for one table per dataset
    datasets = df["dataset"].unique()
    with open(path, "w") as f:
        for ds in datasets:
            sub = df[df["dataset"] == ds].copy()
            sub = sub.sort_values(["model", "algorithm"])
            f.write("% Table for dataset: " + str(ds) + "\n")
            f.write("\\begin{table}[htbp]\n")
            f.write("\\centering\n")
            f.write("\\caption{Results on " + str(ds) + "}\n")
            f.write("\\label{tab:results-" + str(ds).replace(" ", "-") + "}\n")
            f.write("\\begin{tabular}{llccccc}\n")
            f.write("\\toprule\n")
            f.write("Model & Algorithm & NDCG@10 & NDCG@20 & Revenue@10 & Revenue@20 & Time (s) \\\\\n")
            f.write("\\midrule\n")
            for _, r in sub.iterrows():
                ndcg10 = r.get("NDCG@10")
                ndcg20 = r.get("NDCG@20")
                rev10 = r.get("Revenue@10")
                rev20 = r.get("Revenue@20")
                t = r.get("prediction_time")
                ndcg10_s = f"{ndcg10:.4f}" if ndcg10 is not None and pd.notna(ndcg10) else "--"
                ndcg20_s = f"{ndcg20:.4f}" if ndcg20 is not None and pd.notna(ndcg20) else "--"
                rev10_s = f"{rev10:.4f}" if rev10 is not None and pd.notna(rev10) else "--"
                rev20_s = f"{rev20:.4f}" if rev20 is not None and pd.notna(rev20) else "--"
                time_s = f"{t:.4f}" if t is not None and pd.notna(t) else "--"
                f.write(f"{r['model']} & {r['algorithm']} & {ndcg10_s} & {ndcg20_s} & {rev10_s} & {rev20_s} & {time_s} \\\\\n")
            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n\n")
    return


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="Fewer epochs and one model for a fast run")
    p.add_argument("--dataset", choices=["uci", "amazon", "retailrocket"], default=None, help="Run only this dataset (default: first available)")
    p.add_argument("--max-train", type=int, default=None, help="Cap training rows per dataset for faster run (e.g. 5000)")
    args = p.parse_args()
    base = maybe_mount_drive()
    data_dir = get_data_dir(base)
    output_dir = get_output_dir(base)
    os.makedirs(output_dir, exist_ok=True)
    if args.quick:
        max_epochs, patience, models = 3, 1, ["MF"]
    else:
        max_epochs, patience, models = 10, 3, MODELS
    if args.max_train is not None:
        def _subsample_data(dataset_result):
            from data_utils import DatasetResult
            train_df = dataset_result.train_df.head(args.max_train)
            # Keep test users that appear in subsampled train
            train_users = set(train_df["user_id"].unique())
            train_items = set(train_df["item_id"].unique())
            test_df = dataset_result.test_df[
                dataset_result.test_df["user_id"].isin(train_users)
                & dataset_result.test_df["item_id"].isin(train_items)
            ]
            return DatasetResult(
                train_df=train_df, test_df=test_df,
                user_ids=dataset_result.user_ids, item_ids=dataset_result.item_ids,
                revenue_map=dataset_result.revenue_map, revenue_normalized=dataset_result.revenue_normalized,
                item_revenue_avg=dataset_result.item_revenue_avg,
                n_users=dataset_result.n_users, n_items=dataset_result.n_items,
                user2idx=dataset_result.user2idx, item2idx=dataset_result.item2idx,
            )
    else:
        def _subsample_data(d):
            return d
    names = [args.dataset] if args.dataset else ["uci", "amazon", "retailrocket"]
    all_dfs = []
    for name in names:
        data = load_dataset(name, data_dir)
        if data is not None:
            data = _subsample_data(data)
            print(f"Running grid search on {name} (max_epochs={max_epochs}, models={models}, train_rows={len(data.train_df)}) ...")
            df = grid_search(
                name,
                data,
                alphas=[0.0, 0.5],
                betas=[0.0, 0.3],
                models=models,
                max_epochs=max_epochs,
                patience=patience,
            )
            all_dfs.append(df)
            print(f"Done {name}.")
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        csv_path = os.path.join(output_dir, "results_summary.csv")
        combined.to_csv(csv_path, index=False)
        tex_path = os.path.join(output_dir, "results.tex")
        results_to_tex(combined, tex_path)
        print(f"Saved {csv_path} and {tex_path} (all {len(all_dfs)} datasets).")
    else:
        print("No dataset found under", data_dir)
        pd.DataFrame(columns=["dataset", "model", "algorithm", "alpha", "beta", "NDCG@10", "NDCG@20", "Revenue@10", "Revenue@20", "prediction_time"]).to_csv(
            os.path.join(output_dir, "results_summary.csv"), index=False
        )
        with open(os.path.join(output_dir, "results.tex"), "w") as f:
            f.write("% No data run; add datasets to data_dir.\n")


if __name__ == "__main__":
    main()

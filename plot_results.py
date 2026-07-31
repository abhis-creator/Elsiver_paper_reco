"""
Standalone script to generate 4 publication figures from existing results.
Does NOT modify main_colab.py or any training code.

Reads from: results_summary.csv, results_summary_retail.csv, results_summary_amazon.csv
Fallback: parses results.tex, results_retail.tex, results_Amazon.tex if CSV missing.

Generates:
  1. Pareto-style scatter (NDCG@10 vs Revenue@10)
  2. α sensitivity curves (Revenue@10 vs alpha: Base α=0 vs RevLoss α=0.5)
  3. Cross-dataset heatmap of revenue gains (% over Base)
  4. Latency bar chart
  5. β sensitivity (Base β=0 vs PostRev β=0.3, MF)
  6. Adaptive ablation bar chart (MF, phase-2 CSV)
  7. best_variant_summary.csv

Usage: python plot_results.py
Output: figures/ folder with PNG and PDF
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless runs
import matplotlib.pyplot as plt
import numpy as np

try:
    import seaborn as sns
    sns.set_style("whitegrid")
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "dataset" not in df.columns:
        return None
    return df


def parse_tex(path: Path, dataset_name: str) -> pd.DataFrame | None:
    """Parse results .tex into DataFrame. Format: Model & Algorithm & NDCG@10 & NDCG@20 & Revenue@10 & Revenue@20 & Time"""
    if not path.is_file():
        return None
    text = path.read_text()
    pattern = r"([A-Za-z]+) & ([A-Za-z+]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+)"
    rows = []
    for m in re.finditer(pattern, text):
        model, algo, ndcg10, ndcg20, rev10, rev20, time_s = m.groups()
        rows.append({
            "dataset": dataset_name,
            "model": model,
            "algorithm": algo,
            "alpha": 0.5 if "RevLoss" in algo else 0.0,
            "beta": 0.3 if "PostRev" in algo else 0.0,
            "NDCG@10": float(ndcg10),
            "NDCG@20": float(ndcg20),
            "Revenue@10": float(rev10),
            "Revenue@20": float(rev20),
            "prediction_time": float(time_s),
        })
    if not rows:
        return None
    return pd.DataFrame(rows)


def load_all_results() -> pd.DataFrame:
    dfs = []
    for name, csv_name in [
        ("uci", "results_summary.csv"),
        ("retailrocket", "results_summary_retail.csv"),
        ("amazon", "results_summary_amazon.csv"),
    ]:
        df = load_csv(SCRIPT_DIR / csv_name)
        if df is not None:
            df = df.copy()
            df["dataset"] = name
            dfs.append(df)
    seen = {d for df in dfs for d in df["dataset"].unique()}
    for name, tex_name in [
        ("uci", "results.tex"),
        ("retailrocket", "results_retail.tex"),
        ("amazon", "results_Amazon.tex"),
    ]:
        if name in seen:
            continue
        df = parse_tex(SCRIPT_DIR / tex_name, name)
        if df is not None:
            dfs.append(df)
    if not dfs:
        raise FileNotFoundError("No results found. Add CSV or .tex files.")
    return pd.concat(dfs, ignore_index=True)


def plot_pareto(df: pd.DataFrame) -> None:
    datasets = df["dataset"].unique()
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    axes = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 1, 16))
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = df[df["dataset"] == ds].copy()
        for i, (_, row) in enumerate(sub.iterrows()):
            ax.scatter(
                row["NDCG@10"],
                row["Revenue@10"],
                c=[colors[i % 10]],
                s=100,
                alpha=0.8,
                edgecolors="black",
                linewidths=0.5,
            )
            short = f"{row['model'][:2]}-{row['algorithm'][:4]}"
            ax.annotate(
                short,
                (row["NDCG@10"], row["Revenue@10"]),
                fontsize=8,
                xytext=(5, 5),
                textcoords="offset points",
                alpha=0.9,
            )
        ax.set_xlabel("NDCG@10")
        ax.set_ylabel("Revenue@10")
        ax.set_title(f"Pareto: {ds}")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pareto_scatter.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUTPUT_DIR / "pareto_scatter.pdf", bbox_inches="tight")
    plt.close()
    print("Saved figures/pareto_scatter.png, .pdf")


def plot_alpha_sensitivity(df: pd.DataFrame) -> None:
    sub = df[df["algorithm"].isin(["Base", "RevLoss"])].copy()
    sub["alpha"] = sub["algorithm"].map({"Base": 0.0, "RevLoss": 0.5})
    datasets = sub["dataset"].unique()
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    axes = axes[0]
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        d = sub[sub["dataset"] == ds]
        for model in d["model"].unique():
            m = d[d["model"] == model].sort_values("alpha")
            if len(m) < 2:
                continue
            ax.plot(
                m["alpha"],
                m["Revenue@10"],
                "o-",
                label=model,
                linewidth=2,
                markersize=8,
            )
        ax.set_xlabel("α (0=Base, 0.5=RevLoss)")
        ax.set_ylabel("Revenue@10")
        ax.set_title(f"α sensitivity: {ds}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xticks([0.0, 0.5])
        ax.set_xticklabels(["Base\n(α=0)", "RevLoss\n(α=0.5)"])
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "alpha_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUTPUT_DIR / "alpha_sensitivity.pdf", bbox_inches="tight")
    plt.close()
    print("Saved figures/alpha_sensitivity.png, .pdf")


def plot_revenue_gain_heatmap(df: pd.DataFrame) -> None:
    base = df[df["algorithm"] == "Base"][["dataset", "model", "Revenue@10"]].rename(
        columns={"Revenue@10": "base_rev"}
    )
    merged = df.merge(base, on=["dataset", "model"])
    merged["gain_pct"] = 100 * (merged["Revenue@10"] - merged["base_rev"]) / (merged["base_rev"] + 1e-9)
    pivot = merged.pivot_table(
        index=["model", "algorithm"],
        columns="dataset",
        values="gain_pct",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    if HAS_SEABORN:
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".1f",
            cmap="RdYlGn",
            center=0,
            ax=ax,
            cbar_kws={"label": "% Revenue gain over Base"},
        )
    else:
        im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=-20, vmax=20)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{m}-{a}" for m, a in pivot.index])
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                ax.text(j, i, f"{pivot.values[i, j]:.1f}", ha="center", va="center")
        plt.colorbar(im, ax=ax, label="% Revenue gain over Base")
    ax.set_title("Revenue@10 gain over Base (%)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "revenue_gain_heatmap.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUTPUT_DIR / "revenue_gain_heatmap.pdf", bbox_inches="tight")
    plt.close()
    print("Saved figures/revenue_gain_heatmap.png, .pdf")


def load_acpr_mf_ablation() -> pd.DataFrame:
    """MF adaptive + ablation rows from results/results_acpr_ablation.csv."""
    path = SCRIPT_DIR / "results" / "results_acpr_ablation.csv"
    if not path.is_file():
        # Legacy filename from earlier runs
        path = SCRIPT_DIR / "results" / "results_phase2_ablation.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing results_acpr_ablation.csv (or legacy results_phase2_ablation.csv)")
    df = pd.read_csv(path)
    df = df[df["model"] == "MF"].copy()
    label_map = {
        "full": "Full adaptive",
        "no_temporal": "w/o Temporal",
        "no_user": "w/o User",
        "no_context": "w/o Context",
    }
    rows = []
    for dataset in ["amazon", "retailrocket", "uci"]:
        sub = df[df["dataset"] == dataset]
        base_row = sub[(sub["ablation"] == "full") & sub["variant"].str.startswith("Base")]
        if base_row.empty:
            continue
        base_rev = float(base_row.iloc[0]["Revenue@10"])
        for abl, label in label_map.items():
            if abl == "full":
                cand = sub[(sub["ablation"] == "full") & sub["variant"].str.contains("Adaptive", case=False, na=False)]
            else:
                cand = sub[sub["ablation"] == abl]
            if cand.empty:
                continue
            r = cand.iloc[0]
            pct = 100.0 * (float(r["Revenue@10"]) - base_rev) / (base_rev + 1e-9)
            rows.append({
                "dataset": dataset,
                "ablation": abl,
                "label": label,
                "NDCG@10": float(r["NDCG@10"]),
                "Revenue@10": float(r["Revenue@10"]),
                "rev_pct_vs_base": pct,
            })
        fixed = sub[(sub["ablation"] == "full") & sub["variant"].str.contains("fixed alpha", case=False, na=False)]
        if not fixed.empty:
            r = fixed.iloc[0]
            rows.append({
                "dataset": dataset,
                "ablation": "fixed",
                "label": "Fixed RevBCE",
                "NDCG@10": float(r["NDCG@10"]),
                "Revenue@10": float(r["Revenue@10"]),
                "rev_pct_vs_base": 100.0 * (float(r["Revenue@10"]) - base_rev) / (base_rev + 1e-9),
            })
    return pd.DataFrame(rows)


def plot_ablation_bars(abl_df: pd.DataFrame) -> None:
    """Grouped bar: Revenue@10 % change vs Base MF for adaptive variants."""
    ds_order = ["amazon", "retailrocket", "uci"]
    ds_labels = {"amazon": "Amazon", "retailrocket": "RetailRocket", "uci": "UCI"}
    bar_order = ["Fixed RevBCE", "Full adaptive", "w/o Temporal", "w/o User", "w/o Context"]
    colors = {
        "Fixed RevBCE": "#9aa0a6",
        "Full adaptive": "#2e7d32",
        "w/o Temporal": "#f9a825",
        "w/o User": "#ef6c00",
        "w/o Context": "#c62828",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, ds in zip(axes, ds_order):
        sub = abl_df[abl_df["dataset"] == ds].set_index("label").reindex(bar_order).reset_index()
        x = np.arange(len(sub))
        bar_colors = [colors.get(lbl, "steelblue") for lbl in sub["label"]]
        ax.bar(x, sub["rev_pct_vs_base"], color=bar_colors, edgecolor="black", linewidth=0.5)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["label"], rotation=35, ha="right", fontsize=8)
        ax.set_title(ds_labels.get(ds, ds))
        ax.set_ylabel("Revenue@10 change vs Base MF (%)" if ds == ds_order[0] else "")
        ax.grid(True, axis="y", alpha=0.3)
    plt.suptitle("Adaptive RevBCE ablation (MF)", fontsize=12, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(OUTPUT_DIR / f"ablation_bars.{ext}", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved figures/ablation_bars.png, .pdf")


def plot_beta_sensitivity(df: pd.DataFrame) -> None:
    """β sensitivity for RWR: Base (β=0) vs PostRev (β=0.3), MF only."""
    sub = df[(df["model"] == "MF") & df["algorithm"].isin(["Base", "PostRev"])].copy()
    sub["beta"] = sub["algorithm"].map({"Base": 0.0, "PostRev": 0.3})
    ds_order = ["uci", "retailrocket", "amazon"]
    ds_labels = {"amazon": "Amazon", "retailrocket": "RetailRocket", "uci": "UCI"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, ds in zip(axes, ds_order):
        d = sub[sub["dataset"] == ds].sort_values("beta")
        if len(d) < 2:
            continue
        ax2 = ax.twinx()
        l1 = ax.plot(d["beta"], d["Revenue@10"], "o-", color="#2e7d32", linewidth=2, markersize=8, label="Revenue@10")
        l2 = ax2.plot(d["beta"], d["NDCG@10"], "s--", color="#1565c0", linewidth=2, markersize=8, label="NDCG@10")
        ax.set_xlabel("β (RWR weight)")
        ax.set_ylabel("Revenue@10", color="#2e7d32")
        ax2.set_ylabel("NDCG@10", color="#1565c0")
        ax.set_title(f"{ds_labels.get(ds, ds)} — MF + Base model")
        ax.set_xticks([0.0, 0.3])
        ax.set_xticklabels(["0\n(no RWR)", "0.3\n(RWR)"])
        ax.grid(True, alpha=0.3)
        lines = l1 + l2
        ax.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8)
    plt.suptitle("RWR trade-off: β sensitivity (inference reranking)", fontsize=12, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(OUTPUT_DIR / f"beta_sensitivity.{ext}", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved figures/beta_sensitivity.png, .pdf")


def export_best_variant_summary(df: pd.DataFrame) -> None:
    """CSV: best Revenue@10 variant per (dataset, model) and ΔNDCG vs Base."""
    rows = []
    for (dataset, model), grp in df.groupby(["dataset", "model"]):
        base_rows = grp[grp["algorithm"] == "Base"]
        if base_rows.empty:
            continue
        base = base_rows.iloc[0]
        best_idx = grp["Revenue@10"].idxmax()
        best = grp.loc[best_idx]
        rows.append({
            "dataset": dataset,
            "model": model,
            "best_algorithm": best["algorithm"],
            "NDCG@10_base": base["NDCG@10"],
            "NDCG@10_best": best["NDCG@10"],
            "delta_NDCG@10": best["NDCG@10"] - base["NDCG@10"],
            "Revenue@10_base": base["Revenue@10"],
            "Revenue@10_best": best["Revenue@10"],
            "rev_pct_gain": 100.0 * (best["Revenue@10"] - base["Revenue@10"]) / (base["Revenue@10"] + 1e-9),
        })
    out = pd.DataFrame(rows)
    path = OUTPUT_DIR / "best_variant_summary.csv"
    out.to_csv(path, index=False)
    print(f"Saved {path}")


def plot_latency_bar(df: pd.DataFrame) -> None:
    df = df.copy()
    df["model_algo"] = df["model"] + " + " + df["algorithm"]
    datasets = df["dataset"].unique()
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    axes = axes[0]
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = df[df["dataset"] == ds].sort_values("prediction_time", ascending=False)
        x = range(len(sub))
        ax.bar(x, sub["prediction_time"] * 1000, color="steelblue", edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model_algo"], rotation=45, ha="right")
        ax.set_ylabel("Prediction time (ms)")
        ax.set_title(f"Latency: {ds}")
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "latency_bar.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUTPUT_DIR / "latency_bar.pdf", bbox_inches="tight")
    plt.close()
    print("Saved figures/latency_bar.png, .pdf")


def main() -> None:
    print("Loading results...")
    df = load_all_results()
    print(f"Loaded {len(df)} rows from {df['dataset'].nunique()} dataset(s): {list(df['dataset'].unique())}")

    print("Plotting Pareto scatter...")
    plot_pareto(df)

    print("Plotting α sensitivity...")
    plot_alpha_sensitivity(df)

    print("Plotting revenue gain heatmap...")
    plot_revenue_gain_heatmap(df)

    print("Plotting latency bar...")
    plot_latency_bar(df)

    print("Plotting β sensitivity (MF, Base vs PostRev)...")
    plot_beta_sensitivity(df)

    print("Exporting best-variant summary...")
    export_best_variant_summary(df)

    abl_path = SCRIPT_DIR / "results" / "results_acpr_ablation.csv"
    if not abl_path.is_file():
        abl_path = SCRIPT_DIR / "results" / "results_phase2_ablation.csv"
    if abl_path.is_file():
        print("Plotting ACP-R ablation bars (MF)...")
        plot_ablation_bars(load_acpr_mf_ablation())
    else:
        print(f"Skip ablation bars: {abl_path} not found")

    print(f"\nAll figures saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

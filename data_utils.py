"""
Data loaders for UCI Online Retail, Amazon (with price), and RetailRocket.
Chronological 80/20 split, warm-start filtering, min-max normalization for revenue.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# --- Constants ---
RETAILROCKET_VIEW = 1
RETAILROCKET_CART = 2
RETAILROCKET_TRANSACTION = 3

DEFAULT_MIN_INTERACTIONS = 5
TRAIN_RATIO = 0.8


def _min_max_normalize(
    values: np.ndarray, vmin: Optional[float] = None, vmax: Optional[float] = None
) -> Tuple[np.ndarray, float, float]:
    """Normalize to [0, 1]. If vmin/vmax given, use them; else compute from values."""
    if vmin is None:
        vmin = float(np.nanmin(values))
    if vmax is None:
        vmax = float(np.nanmax(values))
    if vmax <= vmin:
        return np.ones_like(values, dtype=np.float64) * 0.5, vmin, vmax
    out = (np.asarray(values, dtype=np.float64) - vmin) / (vmax - vmin)
    return np.clip(out, 0.0, 1.0), vmin, vmax


def _warm_start_filter(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    min_interactions: int = DEFAULT_MIN_INTERACTIONS,
) -> pd.DataFrame:
    """Keep only users and items that appear in both train and test (warm-start).
    We apply this after split: keep only users/items with >= min_interactions in train
    that also appear in test (or we require both periods). Simpler: keep users and items
    that have at least min_interactions in the full set, then split; then restrict test
    to (user,item) where user and item are in train as well.
    """
    user_counts = df.groupby(user_col)[item_col].nunique()
    item_counts = df.groupby(item_col)[user_col].nunique()
    valid_users = set(user_counts[user_counts >= min_interactions].index)
    valid_items = set(item_counts[item_counts >= min_interactions].index)
    df = df[df[user_col].isin(valid_users) & df[item_col].isin(valid_items)]
    return df


def _chronological_split(
    df: pd.DataFrame,
    time_col: str,
    user_col: str,
    item_col: str,
    train_ratio: float = TRAIN_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: first train_ratio of time range = train, rest = test."""
    df = df.sort_values(time_col).reset_index(drop=True)
    n = len(df)
    split_idx = int(n * train_ratio)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    return train_df, test_df


def _warm_start_after_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_col: str,
    item_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Retain only test (user,item) such that user and item appear in train."""
    train_users = set(train_df[user_col].unique())
    train_items = set(train_df[item_col].unique())
    test_df = test_df[
        test_df[user_col].isin(train_users) & test_df[item_col].isin(train_items)
    ]
    return train_df, test_df


# --- Dataset result container ---
class DatasetResult:
    """Consistent interface for loaded dataset."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        revenue_map: Dict[Any, Dict[Any, float]],  # (user_id -> item_id -> raw revenue)
        revenue_normalized: Dict[Any, Dict[Any, float]],  # same keys, normalized [0,1]
        item_revenue_avg: Optional[np.ndarray],  # item-level avg normalized for RWR
        n_users: int,
        n_items: int,
        user2idx: Dict[Any, int],
        item2idx: Dict[Any, int],
    ):
        self.train_df = train_df
        self.test_df = test_df
        self.user_ids = user_ids
        self.item_ids = item_ids
        self.revenue_map = revenue_map
        self.revenue_normalized = revenue_normalized
        self.item_revenue_avg = item_revenue_avg
        self.n_users = n_users
        self.n_items = n_items
        self.user2idx = user2idx
        self.item2idx = item2idx


# --- UCI Online Retail ---
def load_uci_online_retail(
    path: str,
    min_interactions: int = DEFAULT_MIN_INTERACTIONS,
    train_ratio: float = TRAIN_RATIO,
) -> DatasetResult:
    """
    Load UCI Online Retail. Expects CSV with: InvoiceNo, StockCode, Quantity, UnitPrice,
    CustomerID, InvoiceDate. Revenue per (user, item) = sum of UnitPrice * Quantity.
    """
    if path.lower().endswith(".xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    # Standardize column names (some versions use different casing)
    col_map = {
        "invoice no": "InvoiceNo",
        "stock code": "StockCode",
        "quantity": "Quantity",
        "unit price": "UnitPrice",
        "customer id": "CustomerID",
        "invoice date": "InvoiceDate",
    }
    df.columns = [col_map.get(c.strip().lower(), c) for c in df.columns]
    # Remove cancelled (InvoiceNo starting with 'C' or 'c')
    if "InvoiceNo" in df.columns:
        df = df[~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")]
    # Drop missing CustomerID
    df = df.dropna(subset=["CustomerID"])
    # Non-positive quantity or unit price
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]
    # Revenue per line
    df = df.copy()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    # Aggregate per (CustomerID, StockCode)
    agg = (
        df.groupby(["CustomerID", "StockCode"], as_index=False)
        .agg({"Revenue": "sum", "InvoiceDate": "max"})
        .rename(columns={"CustomerID": "user_id", "StockCode": "item_id", "InvoiceDate": "timestamp"})
    )
    # For chronological split we need a single timestamp per (user, item): use last occurrence
    agg["timestamp"] = pd.to_datetime(agg["timestamp"], errors="coerce")
    agg = agg.dropna(subset=["timestamp"])
    agg = _warm_start_filter(
        agg, "user_id", "item_id", min_interactions=min_interactions
    )
    train_df, test_df = _chronological_split(
        agg, "timestamp", "user_id", "item_id", train_ratio
    )
    train_df, test_df = _warm_start_after_split(
        train_df, test_df, "user_id", "item_id"
    )
    # Build revenue maps (raw)
    def _build_revenue_map(d: pd.DataFrame) -> Dict:
        out: Dict[Any, Dict[Any, float]] = {}
        for _, row in d.iterrows():
            u, i, r = row["user_id"], row["item_id"], float(row["Revenue"])
            out.setdefault(u, {})[i] = r
        return out

    train_revenue = _build_revenue_map(train_df)
    all_users = sorted(set(train_df["user_id"].unique()) | set(test_df["user_id"].unique()))
    all_items = sorted(set(train_df["item_id"].unique()) | set(test_df["item_id"].unique()))
    user2idx = {u: i for i, u in enumerate(all_users)}
    item2idx = {i: j for j, i in enumerate(all_items)}
    n_users, n_items = len(user2idx), len(item2idx)
    # Raw revenue for train+test (for Revenue@k we need raw)
    full_revenue: Dict[Any, Dict[Any, float]] = {}
    for u, d in train_revenue.items():
        for i, r in d.items():
            full_revenue.setdefault(u, {})[i] = r
    for _, row in test_df.iterrows():
        u, i, r = row["user_id"], row["item_id"], float(row["Revenue"])
        full_revenue.setdefault(u, {})[i] = r
    # Min-max normalize on training set only
    all_r = []
    for u, items in train_revenue.items():
        for i, r in items.items():
            all_r.append(r)
    r_arr = np.array(all_r) if all_r else np.array([0.0])
    r_norm, r_min, r_max = _min_max_normalize(r_arr)
    # Build normalized revenue map (for loss): use same min/max for test entries
    def _norm_map(revenue_dict: Dict) -> Dict:
        out: Dict[Any, Dict[Any, float]] = {}
        for u, items in revenue_dict.items():
            for i, r in items.items():
                if r_max > r_min:
                    nr = (r - r_min) / (r_max - r_min)
                else:
                    nr = 0.5
                out.setdefault(u, {})[i] = float(np.clip(nr, 0, 1))
        return out

    revenue_normalized = _norm_map(full_revenue)
    # Item-level average normalized revenue (for RWR): over training set
    item_sums: Dict[Any, List[float]] = {}
    for u, items in train_revenue.items():
        for i, r in items.items():
            nr = (r - r_min) / (r_max - r_min) if r_max > r_min else 0.5
            item_sums.setdefault(i, []).append(float(np.clip(nr, 0, 1)))
    item_revenue_avg_arr = np.zeros(n_items)
    for i, idx in item2idx.items():
        if i in item_sums:
            item_revenue_avg_arr[idx] = np.mean(item_sums[i])
        else:
            item_revenue_avg_arr[idx] = 0.0
    return DatasetResult(
        train_df=train_df,
        test_df=test_df,
        user_ids=np.array(all_users),
        item_ids=np.array(all_items),
        revenue_map=full_revenue,
        revenue_normalized=revenue_normalized,
        item_revenue_avg=item_revenue_avg_arr,
        n_users=n_users,
        n_items=n_items,
        user2idx=user2idx,
        item2idx=item2idx,
    )


# --- Amazon (with price) ---
def load_amazon(
    reviews_path: str,
    metadata_path: Optional[str] = None,
    min_interactions: int = DEFAULT_MIN_INTERACTIONS,
    train_ratio: float = TRAIN_RATIO,
) -> DatasetResult:
    """
    Amazon: user = reviewer, item = product; implicit positive = reviewed.
    Revenue proxy: r_ui = price_i from metadata. If metadata_path is None,
    expects reviews_path to have columns that can yield user_id, item_id, timestamp;
    and if no price, use 1.0 per interaction.
    """
    rev = pd.read_csv(reviews_path)
    # Common column names: reviewerID/user_id, asin/item_id, unixReviewTime/timestamp
    rev.columns = [c.strip().lower().replace(" ", "_") for c in rev.columns]
    user_col = "reviewerid" if "reviewerid" in rev.columns else "user_id"
    item_col = "asin" if "asin" in rev.columns else "item_id"
    time_col = "unixreviewtime" if "unixreviewtime" in rev.columns else "timestamp"
    if time_col not in rev.columns and "reviewtime" in rev.columns:
        rev["unixreviewtime"] = pd.to_datetime(rev["reviewtime"], errors="coerce").astype(np.int64) // 10**9
        time_col = "unixreviewtime"
    rev = rev.rename(columns={user_col: "user_id", item_col: "item_id"})
    if time_col != "timestamp":
        rev = rev.rename(columns={time_col: "timestamp"})
    rev = rev[["user_id", "item_id", "timestamp"]].dropna()
    rev = rev.drop_duplicates(subset=["user_id", "item_id"])
    # Price from metadata
    price_map: Dict[Any, float] = {}
    if metadata_path and os.path.isfile(metadata_path):
        meta = pd.read_csv(metadata_path)
        meta.columns = [c.strip().lower() for c in meta.columns]
        if "asin" in meta.columns and "price" in meta.columns:
            for _, row in meta.iterrows():
                try:
                    p = float(row["price"])
                    if p > 0 and np.isfinite(p):
                        price_map[str(row["asin"])] = p
                except (ValueError, TypeError):
                    pass
    # One row per (user, item) with latest timestamp
    rev = rev.sort_values("timestamp").groupby(["user_id", "item_id"], as_index=False).last()
    rev["Revenue"] = rev["item_id"].map(
        lambda x: price_map.get(str(x), 1.0)
    )
    rev = _warm_start_filter(rev, "user_id", "item_id", min_interactions)
    train_df, test_df = _chronological_split(
        rev, "timestamp", "user_id", "item_id", train_ratio
    )
    train_df, test_df = _warm_start_after_split(
        train_df, test_df, "user_id", "item_id"
    )
    all_users = sorted(set(train_df["user_id"].unique()) | set(test_df["user_id"].unique()))
    all_items = sorted(set(train_df["item_id"].unique()) | set(test_df["item_id"].unique()))
    user2idx = {u: i for i, u in enumerate(all_users)}
    item2idx = {i: j for j, i in enumerate(all_items)}
    n_users, n_items = len(user2idx), len(item2idx)
    full_revenue: Dict[Any, Dict[Any, float]] = {}
    for _, row in pd.concat([train_df, test_df]).iterrows():
        u, i, r = row["user_id"], row["item_id"], float(row["Revenue"])
        full_revenue.setdefault(u, {})[i] = r
    train_revenue = {}
    for _, row in train_df.iterrows():
        u, i, r = row["user_id"], row["item_id"], float(row["Revenue"])
        train_revenue.setdefault(u, {})[i] = r
    r_arr = np.array([r for u, d in train_revenue.items() for r in d.values()])
    r_norm, r_min, r_max = _min_max_normalize(r_arr) if len(r_arr) else (np.array([0.5]), 0.0, 1.0)
    if len(r_arr) == 0:
        r_min, r_max = 0.0, 1.0
    revenue_normalized = {}
    for u, items in full_revenue.items():
        for i, r in items.items():
            nr = (r - r_min) / (r_max - r_min) if r_max > r_min else 0.5
            revenue_normalized.setdefault(u, {})[i] = float(np.clip(nr, 0, 1))
    item_sums = {}
    for u, items in train_revenue.items():
        for i, r in items.items():
            nr = (r - r_min) / (r_max - r_min) if r_max > r_min else 0.5
            item_sums.setdefault(i, []).append(float(np.clip(nr, 0, 1)))
    item_revenue_avg_arr = np.zeros(n_items)
    for i, idx in item2idx.items():
        item_revenue_avg_arr[idx] = np.mean(item_sums[i]) if i in item_sums else 0.0
    return DatasetResult(
        train_df=train_df,
        test_df=test_df,
        user_ids=np.array(all_users),
        item_ids=np.array(all_items),
        revenue_map=full_revenue,
        revenue_normalized=revenue_normalized,
        item_revenue_avg=item_revenue_avg_arr,
        n_users=n_users,
        n_items=n_items,
        user2idx=user2idx,
        item2idx=item2idx,
    )


# --- RetailRocket ---
def load_retail_rocket(
    events_path: str,
    min_interactions: int = DEFAULT_MIN_INTERACTIONS,
    train_ratio: float = TRAIN_RATIO,
    view_weight: int = RETAILROCKET_VIEW,
    cart_weight: int = RETAILROCKET_CART,
    transaction_weight: int = RETAILROCKET_TRANSACTION,
) -> DatasetResult:
    """
    RetailRocket events.csv: visitorid, itemid, timestamp, event.
    Value proxy: View=view_weight, Cart=cart_weight, Transaction=transaction_weight;
    r_ui = sum of event weights per (user, item).
    """
    df = pd.read_csv(events_path)
    df.columns = [c.strip().lower() for c in df.columns]
    col_map = {"visitorid": "user_id", "itemid": "item_id", "event": "event"}
    for k, v in col_map.items():
        if k in df.columns:
            df = df.rename(columns={k: v})
    if "timestamp" not in df.columns and "time" in df.columns:
        df = df.rename(columns={"time": "timestamp"})
    event_weight = {
        "view": view_weight,
        "addtocart": cart_weight,
        "cart": cart_weight,
        "transaction": transaction_weight,
        "purchase": transaction_weight,
    }
    df["weight"] = df["event"].astype(str).str.lower().map(
        lambda x: event_weight.get(x, view_weight)
    )
    agg = (
        df.groupby(["user_id", "item_id"], as_index=False)
        .agg({"weight": "sum", "timestamp": "max"})
        .rename(columns={"weight": "Revenue"})
    )
    agg = _warm_start_filter(
        agg, "user_id", "item_id", min_interactions=min_interactions
    )
    train_df, test_df = _chronological_split(
        agg, "timestamp", "user_id", "item_id", train_ratio
    )
    train_df, test_df = _warm_start_after_split(
        train_df, test_df, "user_id", "item_id"
    )
    all_users = sorted(set(train_df["user_id"].unique()) | set(test_df["user_id"].unique()))
    all_items = sorted(set(train_df["item_id"].unique()) | set(test_df["item_id"].unique()))
    user2idx = {u: i for i, u in enumerate(all_users)}
    item2idx = {i: j for j, i in enumerate(all_items)}
    n_users, n_items = len(user2idx), len(item2idx)
    full_revenue = {}
    for _, row in pd.concat([train_df, test_df]).iterrows():
        u, i, r = row["user_id"], row["item_id"], float(row["Revenue"])
        full_revenue.setdefault(u, {})[i] = r
    train_revenue = {}
    for _, row in train_df.iterrows():
        u, i, r = row["user_id"], row["item_id"], float(row["Revenue"])
        train_revenue.setdefault(u, {})[i] = r
    r_arr = np.array([r for u, d in train_revenue.items() for r in d.values()])
    r_norm, r_min, r_max = _min_max_normalize(r_arr) if len(r_arr) else (np.array([0.5]), 0.0, 1.0)
    if len(r_arr) == 0:
        r_min, r_max = 0.0, 1.0
    revenue_normalized = {}
    for u, items in full_revenue.items():
        for i, r in items.items():
            nr = (r - r_min) / (r_max - r_min) if r_max > r_min else 0.5
            revenue_normalized.setdefault(u, {})[i] = float(np.clip(nr, 0, 1))
    item_sums = {}
    for u, items in train_revenue.items():
        for i, r in items.items():
            nr = (r - r_min) / (r_max - r_min) if r_max > r_min else 0.5
            item_sums.setdefault(i, []).append(float(np.clip(nr, 0, 1)))
    item_revenue_avg_arr = np.zeros(n_items)
    for i, idx in item2idx.items():
        item_revenue_avg_arr[idx] = np.mean(item_sums[i]) if i in item_sums else 0.0
    return DatasetResult(
        train_df=train_df,
        test_df=test_df,
        user_ids=np.array(all_users),
        item_ids=np.array(all_items),
        revenue_map=full_revenue,
        revenue_normalized=revenue_normalized,
        item_revenue_avg=item_revenue_avg_arr,
        n_users=n_users,
        n_items=n_items,
        user2idx=user2idx,
        item2idx=item2idx,
    )



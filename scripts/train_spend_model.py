"""Train a per-user monthly spend forecaster on credit card transaction datasets.

What this trains: given a user's last 3 months of spending in a category,
predict next month's spend in that category. The API uses the prediction to
compute projected rewards per card (predicted spend x earn rate).

Datasets:
  sparkov (default)  1.3M transactions, ~990 users, 2019-2020. Auto-downloads
                     from a HuggingFace mirror (no Kaggle login needed).
  ibm                IBM TabFormer, 24M rows. Download manually from
                     https://ibm.box.com/v/tabformer-data or Kaggle
                     (ealtman2019/credit-card-transactions), then pass --path.

Usage:
  python scripts/train_spend_model.py                      # sparkov, auto-download
  python scripts/train_spend_model.py --dataset ibm --path data/raw/ibm/card_transaction.v1.csv
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "data" / "models" / "spend_forecaster.joblib"

SPARKOV_URL = "https://huggingface.co/datasets/pointe77/credit-card-transaction/resolve/main/credit_card_transaction_train.csv"

# Card earn-rate vocabulary used across the project (Plaid-style primaries)
CATEGORIES = ["ENTERTAINMENT", "FOOD_AND_DRINK", "GENERAL_MERCHANDISE", "GENERAL_SERVICES",
              "MEDICAL", "PERSONAL_CARE", "RENT_AND_UTILITIES", "TRANSPORTATION", "TRAVEL"]

SPARKOV_MAP = {
    "grocery_pos": "FOOD_AND_DRINK", "grocery_net": "FOOD_AND_DRINK", "food_dining": "FOOD_AND_DRINK",
    "gas_transport": "TRANSPORTATION",
    "travel": "TRAVEL",
    "entertainment": "ENTERTAINMENT",
    "personal_care": "PERSONAL_CARE",
    "health_fitness": "MEDICAL",
    "shopping_pos": "GENERAL_MERCHANDISE", "shopping_net": "GENERAL_MERCHANDISE",
    "misc_pos": "GENERAL_MERCHANDISE", "misc_net": "GENERAL_MERCHANDISE",
    "kids_pets": "GENERAL_MERCHANDISE", "home": "GENERAL_MERCHANDISE",
}


def mcc_to_category(mcc: int) -> str:
    """Map an MCC merchant code to the project category vocabulary (IBM dataset)."""
    if 3000 <= mcc <= 3999 or mcc in (4511, 4722, 7011):
        return "TRAVEL"
    if mcc in (5411, 5422, 5451, 5462, 5499, 5812, 5813, 5814):
        return "FOOD_AND_DRINK"
    if mcc in (5541, 5542, 4111, 4121, 4131, 4789, 7523):
        return "TRANSPORTATION"
    if mcc in (7832, 7841, 7922, 7929, 7991, 7996, 7999, 5815, 5816, 5817, 5818):
        return "ENTERTAINMENT"
    if 8011 <= mcc <= 8099 or mcc in (5912, 5122):
        return "MEDICAL"
    if mcc in (7230, 7298, 7297):
        return "PERSONAL_CARE"
    if mcc in (4900, 6513, 4814, 4899):
        return "RENT_AND_UTILITIES"
    if 7311 <= mcc <= 7699 or mcc in (8111, 8931, 8999):
        return "GENERAL_SERVICES"
    return "GENERAL_MERCHANDISE"


def download_sparkov() -> Path:
    dest = RAW / "sparkov" / "transactions_train.csv"
    if dest.exists() and dest.stat().st_size > 300_000_000:
        print(f"  using cached {dest.relative_to(ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading Sparkov (~340 MB) from HuggingFace mirror...")
    with requests.get(SPARKOV_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if done % (50 << 20) < (1 << 20):
                    print(f"    {done >> 20} MB...")
    print(f"  saved {dest.stat().st_size >> 20} MB -> {dest.relative_to(ROOT)}")
    return dest


def drop_incomplete_last_month(df: pd.DataFrame, last_day: int) -> pd.DataFrame:
    """A truncated final month would teach the model wrong totals."""
    if last_day < 28:
        last = df["month"].max()
        print(f"  dropping incomplete last month {last} (data ends on day {last_day})")
        df = df[df["month"] < last]
    return df


def load_sparkov(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["trans_date_trans_time", "cc_num", "category", "amt"])
    ts = pd.to_datetime(df["trans_date_trans_time"])
    df["month"] = ts.dt.to_period("M")
    df["category"] = df["category"].map(SPARKOV_MAP)
    df = df.rename(columns={"cc_num": "user", "amt": "amount"})[["user", "month", "category", "amount"]]
    return drop_incomplete_last_month(df, ts.max().day)


def load_ibm(path: Path) -> pd.DataFrame:
    """IBM TabFormer: 24M rows, read in chunks. Columns: User,Card,Year,Month,Day,Time,Amount,...,MCC,..."""
    parts, month_ends = [], []
    for chunk in pd.read_csv(path, usecols=["User", "Year", "Month", "Day", "Amount", "MCC"], chunksize=2_000_000):
        chunk["amount"] = chunk["Amount"].astype(str).str.replace("$", "", regex=False).astype(float)
        chunk = chunk[chunk["amount"] > 0]
        chunk["month"] = pd.PeriodIndex.from_fields(year=chunk["Year"], month=chunk["Month"], freq="M")
        last = chunk["month"].max()
        month_ends.append((last, int(chunk.loc[chunk["month"] == last, "Day"].max())))
        chunk["category"] = chunk["MCC"].astype(int).map(mcc_to_category)
        parts.append(chunk.groupby(["User", "month", "category"], as_index=False)["amount"].sum())
        print(f"    processed {sum(len(p) for p in parts)} aggregated rows...")
    df = pd.concat(parts).groupby(["User", "month", "category"], as_index=False)["amount"].sum()
    global_last = max(m for m, _ in month_ends)
    last_day = max(d for m, d in month_ends if m == global_last)
    return drop_incomplete_last_month(df.rename(columns={"User": "user"}), last_day)


def build_training_table(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly user x category matrix with 0-filled gaps, plus lag features."""
    monthly = df.groupby(["user", "month", "category"], as_index=False)["amount"].sum()

    # dense grid: every user x category x month between dataset start and end
    months = pd.period_range(monthly["month"].min(), monthly["month"].max(), freq="M")
    users = monthly["user"].unique()
    grid = pd.MultiIndex.from_product([users, CATEGORIES, months], names=["user", "category", "month"])
    dense = monthly.set_index(["user", "category", "month"]).reindex(grid, fill_value=0.0).reset_index()

    # keep only each user's active span (IBM users join decades apart; padding
    # their inactive years with zeros would dwarf the real signal)
    span = monthly.groupby("user")["month"].agg(first="min", last="max")
    dense = dense.merge(span, left_on="user", right_index=True)
    dense = dense[(dense["month"] >= dense["first"]) & (dense["month"] <= dense["last"])]
    dense = dense.drop(columns=["first", "last"])

    dense = dense.sort_values(["user", "category", "month"])
    g = dense.groupby(["user", "category"])["amount"]
    for lag in (1, 2, 3):
        dense[f"lag{lag}"] = g.shift(lag)
    dense["roll3"] = (dense["lag1"] + dense["lag2"] + dense["lag3"]) / 3
    dense["active3"] = (dense[["lag1", "lag2", "lag3"]] > 0).sum(axis=1)
    dense["month_num"] = dense["month"].dt.month
    dense["cat_id"] = dense["category"].map({c: i for i, c in enumerate(CATEGORIES)})
    return dense.dropna(subset=["lag3"])


FEATURES = ["lag1", "lag2", "lag3", "roll3", "active3", "month_num", "cat_id"]


def train(table: pd.DataFrame):
    test_month = table["month"].max()
    train_df = table[table["month"] < test_month]
    test_df = table[table["month"] == test_month]
    print(f"  train rows: {len(train_df)}, test rows: {len(test_df)} (test month = {test_month})")

    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.08,
                                          max_depth=6, random_state=42)
    model.fit(train_df[FEATURES].values, train_df["amount"])

    pred = model.predict(test_df[FEATURES].values)
    mae_model = mean_absolute_error(test_df["amount"], pred)
    mae_last = mean_absolute_error(test_df["amount"], test_df["lag1"])
    mae_roll = mean_absolute_error(test_df["amount"], test_df["roll3"])
    print(f"  MAE  model: ${mae_model:.2f} | naive last-month: ${mae_last:.2f} | 3-mo average: ${mae_roll:.2f}")
    print(f"  improvement vs last-month baseline: {100 * (1 - mae_model / mae_last):.1f}%")
    return model, {"mae_model": round(mae_model, 2), "mae_naive_last_month": round(mae_last, 2),
                   "mae_3mo_average": round(mae_roll, 2), "test_month": str(test_month)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sparkov", "ibm"], default="sparkov")
    ap.add_argument("--path", type=Path, help="local CSV path (required for ibm)")
    args = ap.parse_args()

    print(f"[1/3] loading {args.dataset} transactions")
    if args.dataset == "sparkov":
        path = args.path or download_sparkov()
        df = load_sparkov(path)
    else:
        if not args.path:
            raise SystemExit("--path required for ibm (download from https://ibm.box.com/v/tabformer-data)")
        df = load_ibm(args.path)
    print(f"  {len(df)} transactions, {df['user'].nunique()} users, "
          f"{df['month'].min()} - {df['month'].max()}")

    print("[2/3] building monthly features")
    table = build_training_table(df)

    print("[3/3] training HistGradientBoosting forecaster")
    model, metrics = train(table)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "features": FEATURES,
        "categories": CATEGORIES,
        "metrics": metrics,
        "dataset": args.dataset,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, MODEL_PATH)
    print(f"saved -> {MODEL_PATH.relative_to(ROOT)}")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()

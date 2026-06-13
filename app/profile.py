"""User Profile Engine: aggregates Plaid transactions into a spending profile."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_transactions():
    path = ROOT / "data/raw/plaid_transactions.json"
    data = json.loads(path.read_text())
    # Positive amounts are outflows in Plaid; ignore income/transfers
    return [t for t in data["transactions"] if t["amount"] > 0 and t["category"] not in ("TRANSFER_IN", "TRANSFER_OUT", "INCOME")]


def build_profile():
    txs = load_transactions()
    by_cat = defaultdict(lambda: {"total": 0.0, "count": 0, "merchants": defaultdict(float)})
    for t in txs:
        c = by_cat[t["category"]]
        c["total"] += t["amount"]
        c["count"] += 1
        c["merchants"][t["merchant"] or t["name"]] += t["amount"]

    total = sum(c["total"] for c in by_cat.values()) or 1.0
    profile = []
    for cat, c in sorted(by_cat.items(), key=lambda x: -x[1]["total"]):
        top_merchants = sorted(c["merchants"].items(), key=lambda x: -x[1])[:3]
        profile.append({
            "category": cat,
            "total": round(c["total"], 2),
            "share_pct": round(100 * c["total"] / total, 1),
            "count": c["count"],
            "top_merchants": [m for m, _ in top_merchants],
        })
    return {"total_spend": round(total, 2), "n_transactions": len(txs), "categories": profile}


def top_categories(n=3):
    return [c["category"] for c in build_profile()["categories"][:n]]

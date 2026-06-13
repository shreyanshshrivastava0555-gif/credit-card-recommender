"""Spend forecasting: applies the trained model to the user's Plaid history.

Predicts this month's spend per category, then projects rewards per card
(predicted spend x best card earn rate). Train the model first:
    python scripts/train_spend_model.py
"""
from datetime import date
from pathlib import Path

from . import profile, recommender

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "data" / "models" / "spend_forecaster.joblib"

_artifact = None


def load_artifact():
    global _artifact
    if _artifact is None and MODEL_PATH.exists():
        import joblib
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


def monthly_history():
    """category -> {YYYY-MM: spend}, completed months only (current month is partial)."""
    this_month = date.today().strftime("%Y-%m")
    hist = {}
    for t in profile.load_transactions():
        month = t["date"][:7]
        if month >= this_month:
            continue
        hist.setdefault(t["category"], {})[month] = hist.get(t["category"], {}).get(month, 0.0) + t["amount"]
    return hist


def shift_month(ym: str, delta: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    total = y * 12 + (m - 1) + delta
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def forecast_spend():
    art = load_artifact()
    if art is None:
        return None
    hist = monthly_history()
    if not hist:
        return None

    target = date.today().strftime("%Y-%m")
    rows, cats = [], []
    for cat in art["categories"]:
        by_month = hist.get(cat, {})
        lags = [by_month.get(shift_month(target, -i), 0.0) for i in (1, 2, 3)]
        if sum(lags) == 0:
            continue
        roll3 = sum(lags) / 3
        active3 = sum(1 for v in lags if v > 0)
        cat_id = art["categories"].index(cat)
        rows.append(lags + [roll3, active3, int(target[5:7]), cat_id])
        cats.append(cat)
    if not rows:
        return None

    preds = art["model"].predict(rows)
    return {
        "month": target,
        "predictions": {c: round(max(float(p), 0.0), 2) for c, p in zip(cats, preds)},
        "model": {"dataset": art["dataset"], "trained_at": art["trained_at"], "metrics": art["metrics"]},
    }


def forecast_with_recommendations():
    fc = forecast_spend()
    if fc is None:
        return {"error": "No trained model or no spending history. "
                         "Run: python scripts/train_spend_model.py"}
    out = []
    for cat, pred in sorted(fc["predictions"].items(), key=lambda x: -x[1]):
        if pred < 1:
            continue
        ranked = recommender.score_cards(cat)
        if not ranked:
            continue
        best = ranked[0]
        out.append({
            "category": cat,
            "predicted_spend": pred,
            "best_card": best["card"],
            "effective_return_pct": best["effective_return_pct"],
            "projected_rewards": round(pred * best["effective_return_pct"] / 100, 2),
            "rewards_on_1pct_card": round(pred * 0.01, 2),
        })
    total = round(sum(r["projected_rewards"] for r in out), 2)
    baseline = round(sum(r["rewards_on_1pct_card"] for r in out), 2)
    return {
        "forecast_month": fc["month"],
        "projected_total_rewards_best_cards": total,
        "projected_total_rewards_1pct_card": baseline,
        "extra_rewards_per_month": round(total - baseline, 2),
        "categories": out,
        "model": fc["model"],
    }

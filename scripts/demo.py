"""End-to-end demo: profile -> proactive recommendations -> chat queries."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import forecast, recommender

print("=" * 70)
print("SPENDING PROFILE + PROACTIVE RECOMMENDATIONS (from Plaid data)")
print("=" * 70)
result = recommender.recommend_for_profile()
prof = result["profile"]
print(f"Analyzed {prof['n_transactions']} transactions, total spend ${prof['total_spend']}\n")
for r in result["recommendations"]:
    print(f"  {r['category']:<24} ${r['monthly_spend']:>9} ({r['share_pct']}%)")
    print(f"    -> best card: {r['best_card']} ({r['effective_return_pct']}% return)")
    print(f"    -> missed rewards vs basic 1% card: ${r['missed_rewards_vs_1pct_card']}")

print()
print("=" * 70)
print("ML SPEND FORECAST (trained model -> projected rewards this month)")
print("=" * 70)
fc = forecast.forecast_with_recommendations()
if "error" in fc:
    print(f"  {fc['error']}")
else:
    print(f"Forecast for {fc['forecast_month']} "
          f"(model: {fc['model']['dataset']}, MAE ${fc['model']['metrics']['mae_model']})")
    for r in fc["categories"]:
        print(f"  {r['category']:<24} predicted ${r['predicted_spend']:>8}"
              f" -> {r['best_card']} earns ${r['projected_rewards']}")
    print(f"  TOTAL projected rewards: ${fc['projected_total_rewards_best_cards']}"
          f" vs ${fc['projected_total_rewards_1pct_card']} on a basic 1% card"
          f" (+${fc['extra_rewards_per_month']}/month)")

print()
print("=" * 70)
print("CONVERSATIONAL QUERIES")
print("=" * 70)
for q in [
    "Booking a flight to Dubai next week, which card should I use?",
    "Ordering dinner on Swiggy in Bangalore",
    "Shopping on Amazon Japan in Tokyo",
    "Paying rent in the US, best card?",
]:
    r = recommender.recommend(q)
    print(f"\nQ: {q}")
    print(f"   category={r['detected_category']} country={r['detected_country']} llm={r['llm_used']}")
    print(f"   A: {r['explanation']}")
    print(f"   semantic matches: {[m['name'] for m in r['semantic_matches']]}")

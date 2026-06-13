"""Recommendation model: deterministic earn-rate scoring + semantic retrieval + optional LLM explanation."""
import json
import urllib.request

from . import knowledge, profile

# Maps natural-language intent keywords -> Plaid spend categories
INTENT_MAP = {
    "TRAVEL": ["flight", "fly", "airline", "hotel", "trip", "vacation", "travel", "airbnb", "booking", "dubai", "tokyo", "abroad", "international"],
    "FOOD_AND_DRINK": ["food", "dinner", "lunch", "restaurant", "dining", "swiggy", "zomato", "grubhub", "coffee", "starbucks", "eat"],
    "GENERAL_MERCHANDISE": ["shopping", "amazon", "flipkart", "rakuten", "buy", "purchase", "online", "electronics", "clothes"],
    "ENTERTAINMENT": ["movie", "concert", "netflix", "game", "entertainment"],
    "TRANSPORTATION": ["uber", "ola", "taxi", "gas", "fuel", "train", "metro", "commute"],
    "RENT_AND_UTILITIES": ["rent", "utility", "electricity", "bill"],
}

COUNTRY_HINTS = {
    "IN": ["india", "indian", "inr", "rupee", "swiggy", "zomato", "flipkart", "mumbai", "delhi", "bangalore"],
    "US": ["us", "usa", "america", "dollar", "nyc", "states"],
    "JP": ["japan", "japanese", "yen", "tokyo", "osaka", "rakuten", "konbini"],
}

# Categories where a card must explicitly support earning (e.g. rent usually
# incurs processing fees that wipe out rewards on normal cards)
EXPLICIT_ONLY_CATEGORIES = {"RENT_AND_UTILITIES"}


def detect_category(query):
    q = query.lower()
    scores = {cat: sum(1 for kw in kws if kw in q) for cat, kws in INTENT_MAP.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


def detect_country(query):
    import re
    words = set(re.findall(r"[a-z]+", query.lower()))
    for country, kws in COUNTRY_HINTS.items():
        if words & set(kws):
            return country
    return None


def score_cards(category, country=None):
    """Rank cards by effective return for a spend category."""
    cards = knowledge.load_cards()
    if country:
        cards = [c for c in cards if c["country"] == country]
    ranked = []
    for c in cards:
        if category in EXPLICIT_ONLY_CATEGORIES and category not in c["earn_rates"]:
            continue
        rate = c["earn_rates"].get(category, c["base_rate"])
        ranked.append({
            "card": c["name"],
            "country": c["country"],
            "effective_return_pct": rate,
            "annual_fee": c["annual_fee"],
            "why": c["point_value_note"],
            "best_for": c["best_for"],
        })
    return sorted(ranked, key=lambda x: -x["effective_return_pct"])


def ollama_available():
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        return True
    except Exception:
        return False


def llm_explain(query, ranked, category, retrieved=None):
    context = "\n".join(f"- {r['document'][:400]}" for r in (retrieved or [])[:4])
    body = json.dumps({
        "model": "qwen2.5:7b",
        "stream": False,
        "messages": [
            {"role": "system", "content": "You are a credit card rewards advisor for India, US and Japan. Answer in 3-4 sentences using ONLY the card data provided."},
            {"role": "user", "content": f"Question: {query}\nDetected category: {category}\nRanked cards: {json.dumps(ranked[:3])}\nRelated cards from knowledge base:\n{context}\nExplain which card to use and why."},
        ],
    }).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["message"]["content"]


def template_explain(ranked, category, retrieved=None):
    if not ranked:
        if retrieved:
            names = ", ".join(r["name"] for r in retrieved[:3])
            return f"No scored card covers this category, but these match your query: {names}."
        return "No cards in the knowledge base match this query."
    best = ranked[0]
    lines = [
        f"Use the {best['card']} - it returns ~{best['effective_return_pct']}% on {category.replace('_', ' ').lower()} ({best['why']})."
    ]
    if len(ranked) > 1:
        alt = ranked[1]
        lines.append(f"Backup: {alt['card']} at ~{alt['effective_return_pct']}%.")
    return " ".join(lines)


def recommend(query):
    category = detect_category(query) or "GENERAL_MERCHANDISE"
    country = detect_country(query)
    ranked = score_cards(category, country)
    retrieved = knowledge.semantic_search(query, country=country, k=5)
    explanation = (llm_explain(query, ranked, category, retrieved) if ollama_available()
                   else template_explain(ranked, category, retrieved))
    return {
        "query": query,
        "detected_category": category,
        "detected_country": country,
        "recommendations": ranked[:3],
        "semantic_matches": [
            {"name": r["name"], "issuer": r["issuer"], "country": r["country"],
             "annual_fee": r["annual_fee"], "source": r["source"]}
            for r in retrieved
        ],
        "explanation": explanation,
        "llm_used": ollama_available(),
    }


def recommend_for_profile():
    """Proactive recommendations from the user's actual Plaid spending profile."""
    prof = profile.build_profile()
    out = []
    for cat in prof["categories"][:4]:
        ranked = score_cards(cat["category"])
        if not ranked:
            continue
        best = ranked[0]
        current_return = cat["total"] * 0.01  # assume a 1% baseline card today
        optimal_return = cat["total"] * best["effective_return_pct"] / 100
        out.append({
            "category": cat["category"],
            "monthly_spend": cat["total"],
            "share_pct": cat["share_pct"],
            "top_merchants": cat["top_merchants"],
            "best_card": best["card"],
            "effective_return_pct": best["effective_return_pct"],
            "missed_rewards_vs_1pct_card": round(optimal_return - current_return, 2),
        })
    return {"profile": prof, "recommendations": out}

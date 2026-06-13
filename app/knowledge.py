"""Card knowledge base: curated cards + CardInsider India + miles US cards,
indexed in ChromaDB for semantic retrieval. TPG valuations served alongside.
"""
import json
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = str(ROOT / "chroma_db")
COLLECTION = "card_knowledge"


def _read_json(rel):
    path = ROOT / rel
    return json.loads(path.read_text()) if path.exists() else None


def load_cards():
    """Curated 13-card knowledge base with structured earn rates (used for scoring)."""
    return _read_json("data/cards/cards_master.json")["cards"]


def load_india_cards():
    data = _read_json("data/raw/india_cards.json")
    return data["cards"] if data else []


def load_miles_cards():
    data = _read_json("data/raw/miles/credit_cards.json")
    if not data:
        return []
    return [c for c in data["data"] if c.get("availability") != "discontinued"]


def load_point_values():
    """rewards-currency display name (lower) -> cents per point, from miles valuations."""
    data = _read_json("data/raw/miles/valuations.json")
    if not data:
        return {}
    return {v["display_name"].lower(): v["value"] for v in data["data"]["valuations"].values()}


def load_tpg_valuations():
    data = _read_json("data/raw/tpg_valuations.json")
    return data or {"valuations": [], "as_of": None}


def load_us_offers():
    offers = _read_json("data/raw/us_card_offers.json")
    if not offers:
        return {}
    by_name = {}
    for o in offers:
        if o.get("discontinued") or not o.get("offers"):
            continue
        best = max(o["offers"], key=lambda x: sum(a.get("amount", 0) for a in x["amount"]))
        by_name[o["name"].lower()] = {
            "signup_bonus": sum(a.get("amount", 0) for a in best["amount"]),
            "signup_spend": best.get("spend", 0),
            "signup_days": best.get("days", 90),
        }
    return by_name


# ------------------------------------------------------------- documents

def card_to_document(card):
    rates = ", ".join(f"{k}: {v}%" for k, v in card["earn_rates"].items())
    return (
        f"{card['name']} ({card['issuer']}, {card['country']}). "
        f"Annual fee: {card['annual_fee']}. Base earn rate {card['base_rate']}%. "
        f"Category rewards: {rates}. {card['point_value_note']}. "
        f"Perks: {'; '.join(card['perks'])}. Best for: {card['best_for']}. "
        f"Foreign transaction fee: {card['fx_fee']}%."
    )


def india_card_to_document(card):
    parts = [f"{card['name']} ({card['issuer']}, India)."]
    if card.get("joining_fee"):
        parts.append(f"Joining fee {card['joining_fee']}, annual fee {card.get('annual_fee', 'N/A')}.")
    if card.get("best_suited_for"):
        parts.append(f"Best suited for {card['best_suited_for']}.")
    if card.get("reward_type"):
        parts.append(f"Reward type: {card['reward_type']}.")
    if card.get("rating"):
        parts.append(f"Rated {card['rating']}.")
    for section in ("Rewards Rate", "Welcome Benefits", "Reward Redemption", "Movie & Dining",
                    "Travel", "Domestic Lounge Access", "International Lounge Access",
                    "Fuel Surcharge Waiver", "Spend-Based Waiver", "Foreign Currency Markup"):
        text = (card.get("sections") or {}).get(section)
        if text and text.upper() != "N/A":
            parts.append(f"{section}: {text}.")
    if card.get("pros"):
        parts.append("Pros: " + " ".join(card["pros"][:2]))
    if card.get("cons"):
        parts.append("Cons: " + " ".join(card["cons"][:1]))
    return " ".join(parts)[:2000]


def miles_card_to_document(card, point_values):
    parts = [f"{card['card_name']} ({card.get('issuer', 'US issuer')}, US, {card.get('network', '')} {card.get('card_type', '')})."]
    fee = card.get("annual_fee")
    parts.append(f"Annual fee: ${fee}." if fee is not None else "")
    currency = card.get("rewards_currency") or ""
    if currency:
        cpp = point_values.get(currency.lower())
        parts.append(f"Earns {currency}" + (f" (worth ~{cpp} cents/point)." if cpp else "."))
    mult = card.get("reward_multipliers") or []
    if mult:
        rates = "; ".join(f"{m['rate']} on {m['category']}" for m in mult[:6])
        parts.append(f"Earning rates: {rates}.")
    if card.get("sign_up_bonus"):
        parts.append(f"Sign-up bonus: {card['sign_up_bonus']}.")
    if card.get("ongoing_annual_value"):
        parts.append(f"Estimated ongoing annual value ${card['ongoing_annual_value']}.")
    ftf = card.get("foreign_transaction_fee")
    if ftf is not None:
        parts.append(f"Foreign transaction fee {ftf}%.")
    return " ".join(p for p in parts if p)[:2000]


def all_documents():
    """(ids, documents, metadatas) across every source."""
    ids, docs, metas = [], [], []

    for c in load_cards():
        ids.append(c["id"])
        docs.append(card_to_document(c))
        metas.append({"name": c["name"], "country": c["country"], "issuer": c["issuer"],
                      "source": "curated", "annual_fee": str(c["annual_fee"])})

    for c in load_india_cards():
        ids.append(f"in_{c['slug']}")
        docs.append(india_card_to_document(c))
        metas.append({"name": c["name"], "country": "IN", "issuer": c["issuer"] or "India",
                      "source": "cardinsider", "annual_fee": str(c.get("annual_fee") or "N/A")})

    point_values = load_point_values()
    for c in load_miles_cards():
        fee = c.get("annual_fee")
        ids.append(f"us_{c['slug']}")
        docs.append(miles_card_to_document(c, point_values))
        metas.append({"name": c["card_name"], "country": "US", "issuer": c.get("issuer") or "US issuer",
                      "source": "miles", "annual_fee": f"${fee:,}" if fee is not None else "N/A"})

    return ids, docs, metas


# ------------------------------------------------------------- chroma

def build_collection(reset=False):
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    coll = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = all_documents()
    if coll.count() >= len(ids):
        return coll
    coll.upsert(ids=ids, documents=docs, metadatas=metas)
    return coll


def semantic_search(query, country=None, k=4):
    coll = build_collection()
    where = {"country": country} if country else None
    res = coll.query(query_texts=[query], n_results=min(k, coll.count()), where=where)
    return [
        {"id": i, "document": d, **m}
        for i, d, m in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])
    ]

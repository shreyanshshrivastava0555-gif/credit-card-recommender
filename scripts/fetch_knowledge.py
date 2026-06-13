"""Fetch all card-knowledge data sources into data/raw/.

Sources:
  1. US card offers JSON  (credit-card-bonuses-api, updated daily)
  2. Miles project data   (credit_cards / transfer_partners / valuations via api.askmiles.ai)
  3. TPG point valuations (scraped from thepointsguy.com monthly table)
  4. India card details   (scraped from cardinsider.com WordPress API + card pages)

Usage:
  python scripts/fetch_knowledge.py            # fetch everything
  python scripts/fetch_knowledge.py --only tpg # one source: us|miles|tpg|india
  python scripts/fetch_knowledge.py --limit 20 # cap India card pages (testing)
"""
import argparse
import html as html_lib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/125 Safari/537.36"}


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(f"  saved -> {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


def strip_tags(fragment: str) -> str:
    fragment = re.sub(r"<(script|style).*?</\1>", " ", fragment, flags=re.S)
    fragment = re.sub(r"</(li|p|tr|h[1-6])>", "\n", fragment)
    fragment = re.sub(r"<[^>]+>", " ", fragment)
    fragment = html_lib.unescape(fragment)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in fragment.split("\n")]
    return "\n".join(ln for ln in lines if ln)


# ---------------------------------------------------------------- 1. US offers

def fetch_us_offers():
    print("[1/4] US card offers (credit-card-bonuses-api)")
    url = "https://raw.githubusercontent.com/andenacitelli/credit-card-bonuses-api/main/exports/data.json"
    data = requests.get(url, headers=UA, timeout=60).json()
    print(f"  {len(data)} cards")
    save(RAW / "us_card_offers.json", data)


# ---------------------------------------------------------------- 2. miles API

def fetch_miles():
    print("[2/4] Miles project data (api.askmiles.ai)")
    base = "https://api.askmiles.ai/api/public/exports"
    for name in ("credit_cards", "transfer_partners", "valuations"):
        data = requests.get(f"{base}/{name}", headers=UA, timeout=60).json()
        inner = data.get("data", data) if isinstance(data, dict) else data
        print(f"  {name}: {len(inner)} entries")
        save(RAW / "miles" / f"{name}.json", data)


# ---------------------------------------------------------------- 3. TPG

def fetch_tpg():
    print("[3/4] TPG monthly point valuations")
    url = "https://thepointsguy.com/loyalty-programs/monthly-valuations/"
    page = requests.get(url, headers=UA, timeout=60).text

    title = re.search(r"<title>(.*?)</title>", page, re.S)
    month = re.search(r"([A-Z][a-z]+ \d{4})", title.group(1)) if title else None

    categories = {
        "What are credit card points": "Transferable Points",
        "Bilt Points": "Transferable Points",
        "airline points": "Airline Miles",
        "hotel points": "Hotel Points",
    }
    valuations = []
    # h2 heading chunks, each containing one valuations table
    chunks = re.split(r"<h2[^>]*>", page)
    for chunk in chunks:
        heading = strip_tags(chunk[:200]).split("\n")[0]
        category = next((cat for key, cat in categories.items() if key.lower() in heading.lower()), None)
        if not category:
            continue
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", chunk, re.S):
            cells = [strip_tags(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
            if len(cells) < 2 or not cells[0]:
                continue
            value = re.search(r"(\d+(?:\.\d+)?)", cells[1])
            if not value:
                continue
            valuations.append({
                "program": cells[0].split("\n")[0],
                "cents_per_point": float(value.group(1)),
                "category": category,
                "notes": cells[2].split("\n")[0][:200] if len(cells) > 2 and cells[2] else "",
            })
    print(f"  {len(valuations)} programs ({month.group(1) if month else 'unknown month'})")
    save(RAW / "tpg_valuations.json", {
        "source": url,
        "as_of": month.group(1) if month else None,
        "fetched_at": now_iso(),
        "unit": "cents_per_point",
        "valuations": valuations,
    })


# ---------------------------------------------------------------- 4. CardInsider

CI = "https://cardinsider.com/wp-json/wp/v2"
FACT_KEYS = {
    "joining fee": "joining_fee",
    "annual fee": "annual_fee",
    "best suited for": "best_suited_for",
    "reward type": "reward_type",
}


def ci_get(path, **params):
    r = requests.get(f"{CI}/{path}", params=params, headers=UA, timeout=60)
    r.raise_for_status()
    return r


SKIP_HEADINGS = ("rewards and benefits", "fees & charges", "fees &amp; charges", "product details",
                 "pros/cons", "quick links", "contact info", "© copyright", "made with")


def parse_card_page(page: str) -> dict:
    out = {"facts": {}, "sections": {}, "pros": [], "cons": []}

    for m in re.finditer(r'<span class="title">(.*?)</span><span class="meta">(.*?)</span>', page, re.S):
        key = strip_tags(m.group(1)).lower().strip()
        if key in FACT_KEYS:
            out["facts"][FACT_KEYS[key]] = strip_tags(m.group(2)).replace("\n", " ").strip()

    # heading followed by its content block, ends at the next heading
    blocks = re.split(r'<h([34])[^>]*class="brxe-heading[^"]*"[^>]*>', page)
    # re.split with capture group yields [pre, tag, rest, tag, rest, ...]
    for i in range(1, len(blocks) - 1, 2):
        rest = blocks[i + 1]
        close = rest.find(f"</h{blocks[i]}>")
        if close == -1:
            continue
        heading = strip_tags(rest[:close]).replace("\n", " ").strip()
        body = rest[close:]
        low = heading.lower()
        if not heading or len(heading) > 60 or any(s in low for s in SKIP_HEADINGS):
            continue
        if low in ("pros", "cons"):
            first_list = re.search(r"<ul[^>]*>(.*?)</ul>", body, re.S)
            if first_list:
                items = [strip_tags(li) for li in re.findall(r"<li[^>]*>(.*?)</li>", first_list.group(1), re.S)]
                out[low] = [i.replace("\n", " ").strip() for i in items if i.strip()]
            continue
        rating = re.search(r'class="brxe-rating"', body[:300])
        if rating:  # card-name heading; the rating value looks like "( 4 / 5 )"
            value = re.search(r"\(\s*([\d.]+)\s*/\s*5\s*\)", strip_tags(body[:2000]))
            if value:
                out["facts"]["rating"] = f"{value.group(1)}/5"
            continue
        text = re.search(r'<div[^>]*class="brxe-text(?:-basic)?[^"]*"[^>]*>(.*?)</div>', body, re.S)
        if text:
            content = strip_tags(text.group(1)).strip()
            if content and heading not in out["sections"]:
                out["sections"][heading] = content
    return out


ACRONYMS = {"hdfc": "HDFC", "sbi": "SBI", "icici": "ICICI", "idfc": "IDFC", "rbl": "RBL",
            "hsbc": "HSBC", "idbi": "IDBI", "au": "AU", "amex": "AmEx", "bobcard": "BOBCARD",
            "yes": "YES", "indusind": "IndusInd", "pnb": "PNB", "boi": "BOI", "uco": "UCO"}


def issuer_from_url(url: str) -> str:
    slug = url.split("cardinsider.com/")[-1].strip("/").split("/")[0]
    return " ".join(ACRONYMS.get(w, w.capitalize()) for w in slug.split("-"))


def fetch_cardinsider(limit=None):
    print("[4/4] India card details (cardinsider.com)")

    cards, page_n = [], 1
    while True:
        r = ci_get("credit_cards", per_page=100, page=page_n)
        for c in r.json():
            cards.append({
                "name": html_lib.unescape(c["title"]["rendered"]).strip(),
                "slug": c["slug"],
                "url": c["link"],
                "issuer": issuer_from_url(c["link"]),
                "updated": c.get("modified", ""),
            })
        if page_n >= int(r.headers.get("X-WP-TotalPages", 1)):
            break
        page_n += 1
    if limit:
        cards = cards[:limit]
    print(f"  {len(cards)} cards listed, scraping detail pages...")

    def scrape(card):
        try:
            page = requests.get(card["url"], headers=UA, timeout=60).text
            detail = parse_card_page(page)
            card.update(detail.pop("facts"))
            card.update(detail)
            return card, None
        except Exception as e:
            return card, str(e)

    done, failed = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(scrape, c) for c in cards]
        for i, f in enumerate(as_completed(futures), 1):
            card, err = f.result()
            (failed if err else done).append(card)
            if i % 50 == 0 or i == len(cards):
                print(f"  {i}/{len(cards)} pages done ({len(failed)} failed)")
            time.sleep(0.05)

    done.sort(key=lambda c: (c["issuer"], c["name"]))
    save(RAW / "india_cards.json", {
        "source": "https://cardinsider.com",
        "fetched_at": now_iso(),
        "count": len(done),
        "failed": [c["url"] for c in failed],
        "cards": done,
    })


# ----------------------------------------------------------------

FETCHERS = {"us": fetch_us_offers, "miles": fetch_miles, "tpg": fetch_tpg, "india": fetch_cardinsider}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=FETCHERS, help="fetch a single source")
    ap.add_argument("--limit", type=int, help="max India card pages to scrape")
    args = ap.parse_args()

    targets = [args.only] if args.only else list(FETCHERS)
    for name in targets:
        try:
            if name == "india":
                FETCHERS[name](limit=args.limit)
            else:
                FETCHERS[name]()
        except Exception as e:
            print(f"  FAILED {name}: {e}", file=sys.stderr)
    print("done.")

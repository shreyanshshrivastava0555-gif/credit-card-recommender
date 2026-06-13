"""Fetch sandbox transactions from Plaid and save to data/raw/plaid_transactions.json."""
import json
import os
import sys
import time
import urllib.request

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = {}
for line in (ROOT / ".env").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        ENV[k] = v

BASE = "https://sandbox.plaid.com"
CREDS = {"client_id": ENV["PLAID_CLIENT_ID"], "secret": ENV["PLAID_SECRET"]}


def post(path, body):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps({**CREDS, **body}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def main():
    pub = post("/sandbox/public_token/create", {
        "institution_id": "ins_109508",
        "initial_products": ["transactions"],
        "options": {"override_username": "user_transactions_dynamic", "override_password": "pass"},
    })
    access = post("/item/public_token/exchange", {"public_token": pub["public_token"]})["access_token"]

    # Refresh a few times so the dynamic user generates extra recurring transactions
    for _ in range(3):
        try:
            post("/transactions/refresh", {"access_token": access})
            time.sleep(2)
        except Exception:
            break

    txs, cursor, has_more = [], None, True
    while has_more:
        body = {"access_token": access, "count": 500}
        if cursor:
            body["cursor"] = cursor
        try:
            resp = post("/transactions/sync", body)
        except Exception:
            time.sleep(3)  # PRODUCT_NOT_READY right after link
            continue
        txs.extend(resp["added"])
        cursor = resp["next_cursor"]
        has_more = resp["has_more"]

    accounts = post("/accounts/get", {"access_token": access})["accounts"]

    out = {
        "accounts": accounts,
        "transactions": [
            {
                "date": t["date"],
                "name": t["name"],
                "merchant": t.get("merchant_name"),
                "amount": t["amount"],
                "currency": t.get("iso_currency_code", "USD"),
                "category": (t.get("personal_finance_category") or {}).get("primary", "OTHER"),
                "category_detail": (t.get("personal_finance_category") or {}).get("detailed", ""),
                "account_id": t["account_id"],
                "pending": t["pending"],
            }
            for t in txs
        ],
    }
    dest = ROOT / "data/raw/plaid_transactions.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"saved {len(out['transactions'])} transactions, {len(accounts)} accounts -> {dest}")


if __name__ == "__main__":
    main()

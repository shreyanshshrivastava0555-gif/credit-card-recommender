# Credit Card Recommendation AI

Conversational AI that tells you which credit card to use for every purchase to maximize rewards — across **India, US, and Japan**.

## How it works

```
Plaid Sandbox API ──> Profile Engine (spend by category)
                                         │
Card knowledge (13 cards, 3 countries) ──┤
  └─> ChromaDB (MiniLM embeddings)       ▼
                              Recommendation Model
                    (earn-rate scoring + semantic retrieval)
                                         │
                              LLM explanation layer
                    (Ollama Qwen2.5 if installed, template fallback)
```

- **One trained model** — a spend forecaster (scikit-learn gradient boosting) trained on the Sparkov 1.3M-transaction dataset predicts next-month spend per category; recommendations multiply it by card earn rates to project rewards in dollars. Everything else is deterministic scoring + vector retrieval + LLM reasoning.
- **Data sources** (all fetched automatically, see `RESOURCES.md`):
  - Plaid Sandbox — realistic credit card transactions (live API)
  - [Credit Card Bonuses API](https://github.com/andenacitelli/credit-card-bonuses-api) — 175 US card offers
  - [Miles project](https://github.com/assareh/miles) — 186 US cards + transfer partners + point valuations
  - [CardInsider](https://cardinsider.com) — 536 Indian cards (fees, reward rates, benefits, pros/cons)
  - [TPG monthly valuations](https://thepointsguy.com/loyalty-programs/monthly-valuations/) — cents-per-point for 34 programs
  - Curated category earn-rates for HDFC/SBI/Axis/ICICI (IN), Chase/Amex/Citi/CapOne/Bilt (US), Rakuten/JCB/Sony (JP)

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # fill in your Plaid sandbox keys
.venv/bin/python scripts/fetch_plaid.py       # pull transactions
.venv/bin/python scripts/fetch_knowledge.py   # download/scrape all card data (US offers, miles, TPG, India)
.venv/bin/python scripts/ingest.py            # build ChromaDB index
.venv/bin/python scripts/fetch_kaggle.py      # Kaggle datasets (India + IBM 24M; needs KAGGLE_API_TOKEN in .env)
.venv/bin/python scripts/train_spend_model.py # train spend forecaster (Sparkov, auto-downloads 340MB)
.venv/bin/python scripts/train_spend_model.py --dataset ibm --path data/raw/ibm/credit_card_transactions-ibm_v2.csv  # better: 24M rows
```

## Run

```bash
.venv/bin/uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000** — full web UI with dashboard (spending, ML forecast,
best cards), chat, semantic card explorer (~750 cards), and point valuations.

| Endpoint | What it does |
|---|---|
| `GET /` | Web UI |
| `GET /profile` | Spending profile from Plaid transactions |
| `GET /recommendations` | Best card per spend category + missed rewards |
| `GET /forecast` | ML-predicted spend this month per category + projected rewards per card |
| `POST /chat` `{"message": "booking flight to Dubai, which card?"}` | Conversational recommendation |
| `GET /cards` | Curated card knowledge base (structured earn rates) |
| `GET /cards/search?q=...&country=IN` | Semantic search across all ~750 indexed cards |
| `GET /valuations` | TPG cents-per-point valuations |

## Optional: real LLM answers

Install [Ollama](https://ollama.com/download) and run `ollama pull qwen2.5:7b`.
The `/chat` endpoint auto-detects it and switches from template answers to LLM reasoning.

## Demo

```bash
.venv/bin/python scripts/demo.py
```

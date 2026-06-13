# Credit Card Recommendation AI — Datasets & APIs

All direct links for Project 03 (India / US / Japan card recommendation agent).
API keys live in `.env` (gitignored — never commit it).

## APIs

| API | Link | Notes |
|---|---|---|
| **Plaid** (transactions) | https://plaid.com/docs/sandbox/ | Key in `.env`. Sandbox test user: `user_transactions_dynamic` (any password) → realistic credit card transactions |
| **Plaid OpenAPI spec** | https://github.com/plaid/plaid-openapi | Full API schema (`2020-09-14.yml`) — official Python client: `pip install plaid-python` |
| Capital One Nessie (mock banking) | http://api.nessieisreal.com/ | Sign in with GitHub → free key |
| Ollama (Qwen2.5, local LLM) | https://ollama.com/library/qwen2.5 | No key needed |
| HuggingFace (embeddings token) | https://huggingface.co/settings/tokens | Free |
| Kaggle API token | https://www.kaggle.com/settings | Free — "Create New Token" |
| Anthropic Claude (optional prod LLM) | https://console.anthropic.com/settings/keys | $5 credit |
| Twilio (WhatsApp expiry alerts) | https://www.twilio.com/try-twilio | $15 trial |

## Card Knowledge (RAG knowledge base)

| Resource | Direct link |
|---|---|
| US card offers JSON (updated daily) | https://raw.githubusercontent.com/andenacitelli/credit-card-bonuses-api/main/exports/data.json |
| US card offers CSV | https://raw.githubusercontent.com/andenacitelli/credit-card-bonuses-api/main/exports/data.csv |
| Miles project data (`credit_cards.json`, `transfer_partners.json`, valuations) | https://github.com/assareh/miles — data served from `https://api.askmiles.ai/api/public/exports/{credit_cards,transfer_partners,valuations}` |
| India — CardInsider structured API (536 cards) | https://cardinsider.com/wp-json/wp/v2/credit_cards?per_page=100 |
| RewardsCC API (paid, full US category data) | https://rewardscc.com/ |
| India — CardInsider (scrape) | https://cardinsider.com/ |
| India — CardExpert (scrape) | https://www.cardexpert.in/ |
| India — HDFC cards hub | https://www.hdfcbank.com/personal/pay/cards/credit-cards |
| India — SBI Card | https://www.sbicard.com/en/personal/credit-cards.page |
| India — Axis Bank | https://www.axisbank.com/retail/cards/credit-card |
| India — ICICI Bank | https://www.icicibank.com/personal-banking/cards/credit-card |
| US — Chase | https://creditcards.chase.com/ |
| US — Amex | https://www.americanexpress.com/us/credit-cards/ |
| US — Citi | https://www.citi.com/credit-cards/ |
| US — Capital One | https://www.capitalone.com/credit-cards/ |
| Japan — Rakuten Card | https://www.rakuten-card.co.jp/card/rakuten-card/ |
| Japan — JCB Original Series | https://www.jcb-originalseries.jp/ |
| Japan — Sony Card | https://sonybank.jp/products/creditcard/ |
| Point valuations — TPG (monthly) | https://thepointsguy.com/loyalty-programs/monthly-valuations/ |
| Point valuations — NerdWallet | https://www.nerdwallet.com/travel/learn/airline-miles-and-hotel-points-valuations |

## Transaction Datasets (user spend profile)

| Dataset | Direct link |
|---|---|
| IBM synthetic credit card transactions (24M, has MCC categories) | https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions |
| IBM mirror (no Kaggle login) | https://ibm.box.com/v/tabformer-data |
| Sparkov simulated transactions (1.3M, merchant categories) | https://www.kaggle.com/datasets/kartik2112/fraud-detection |
| Sparkov mirror (no Kaggle login — used by `scripts/train_spend_model.py`) | https://huggingface.co/datasets/pointe77/credit-card-transaction |
| India credit card spending habits (city / category / card type) | https://www.kaggle.com/datasets/thedevastator/analyzing-credit-card-spending-habits-in-india |
| PaySim (optional, volume only — no merchant categories) | https://www.kaggle.com/datasets/ealaxi/paysim1 |

## Fetching everything

`python scripts/fetch_knowledge.py` downloads/scrapes all card-knowledge sources into `data/raw/`:
`us_card_offers.json` (175 US offers) · `miles/*.json` (186 US cards, transfer partners, valuations) ·
`tpg_valuations.json` (34 programs, monthly) · `india_cards.json` (536 Indian cards from CardInsider).
CardExpert has no structured API (plain blog posts), so CardInsider is the India source.

## Recommended stack

- **Live transactions**: Plaid Sandbox (`user_transactions_dynamic`)
- **Bulk history** (spend predictor): IBM dataset or Sparkov CSV
- **Card knowledge**: Bonuses API JSON + Miles data (US) · CardInsider scrape (India) · Rakuten/JCB scrape (Japan) → ChromaDB
- **Valuations**: TPG monthly table
- **No model training needed** — Qwen2.5 via Ollama does the reasoning

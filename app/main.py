"""FastAPI app - Credit Card Recommendation AI."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import forecast, knowledge, profile, recommender

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Credit Card Recommendation AI", version="0.2.0")


class ChatQuery(BaseModel):
    message: str


@app.get("/api")
def api_info():
    return {
        "service": "Credit Card Recommendation AI (IN/US/JP)",
        "endpoints": ["/cards", "/cards/search", "/profile", "/recommendations",
                      "/forecast", "/valuations", "/chat (POST)"],
        "llm": "ollama qwen2.5" if recommender.ollama_available() else "template fallback (install Ollama for LLM answers)",
    }


@app.get("/cards")
def cards():
    return knowledge.load_cards()


@app.get("/cards/search")
def cards_search(q: str, country: str = None, k: int = 12):
    """Semantic search across the full knowledge base (~750 cards)."""
    return knowledge.semantic_search(q, country=country or None, k=k)


@app.get("/valuations")
def valuations():
    """TPG monthly cents-per-point valuations."""
    return knowledge.load_tpg_valuations()


@app.get("/profile")
def user_profile():
    return profile.build_profile()


@app.get("/recommendations")
def recommendations():
    return recommender.recommend_for_profile()


@app.get("/forecast")
def spend_forecast():
    """ML forecast of this month's spend per category + projected rewards."""
    return forecast.forecast_with_recommendations()


@app.post("/chat")
def chat(q: ChatQuery):
    return recommender.recommend(q.message)


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

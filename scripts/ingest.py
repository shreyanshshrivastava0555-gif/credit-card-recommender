"""Build the ChromaDB card-knowledge collection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import knowledge

coll = knowledge.build_collection(reset=True)
print(f"ingested {coll.count()} cards into ChromaDB at {knowledge.CHROMA_DIR}")
res = knowledge.semantic_search("best card for booking international flights")
print("sanity search ->", [r["name"] for r in res])

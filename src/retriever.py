"""
Retrieval used by both the agent and the search.py test script.
"""

from functools import lru_cache
from pathlib import Path

import chromadb

from embeddings import embed_query
from load_docs import is_arabic, normalize_arabic

DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION = "clinic_docs"


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_collection(COLLECTION)


def retrieve(question: str, k: int = 4, lang: str | None = None) -> list[dict]:
    """Return the k most relevant sections as plain dicts, best first."""
    query = normalize_arabic(question) if is_arabic(question) else question
    results = get_collection().query(
        query_embeddings=[embed_query(query)],
        n_results=k,
        where={"language": lang} if lang else None,
    )
    hits = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        hits.append(
            {
                "doc_id": meta["doc_id"],
                "title": meta["title"],
                "section": meta["section"],
                "language": meta["language"],
                "text": results["documents"][0][i],
                "score": round(1 - results["distances"][0][i], 3),  # cosine similarity
            }
        )
    return hits

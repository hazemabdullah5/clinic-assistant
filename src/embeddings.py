"""
Embedding model wrapper.

Default: intfloat/multilingual-e5-small (~470 MB, supports Arabic, fast on a laptop CPU).
Stronger option: BAAI/bge-m3 (~2.2 GB, better quality, slower).
Change the model with an environment variable, e.g. in Git Bash:
    export EMBEDDING_MODEL=BAAI/bge-m3
Re-run ingest.py after changing the model.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()  # so EMBEDDING_MODEL can be set in .env

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    print(f"Loading embedding model: {MODEL_NAME} (first run downloads it)...")
    return SentenceTransformer(MODEL_NAME)


def _needs_e5_prefix() -> bool:
    # E5 models were trained with "query: " / "passage: " prefixes and work
    # noticeably worse without them. BGE-M3 does not need prefixes.
    return "e5" in MODEL_NAME.lower()


def embed_passages(texts: list[str]) -> list[list[float]]:
    if _needs_e5_prefix():
        texts = [f"passage: {t}" for t in texts]
    vectors = get_model().encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    if _needs_e5_prefix():
        text = f"query: {text}"
    return get_model().encode([text], normalize_embeddings=True)[0].tolist()


def embed_queries(texts: list[str]):
    """Embed many short messages at once (used by the intent router). Returns a numpy array."""
    if _needs_e5_prefix():
        texts = [f"query: {t}" for t in texts]
    return get_model().encode(texts, normalize_embeddings=True)

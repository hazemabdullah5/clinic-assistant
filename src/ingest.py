"""
Step 5: embed all chunks and store them in a local Chroma vector database.

Run from the project folder:
    python src/ingest.py

Re-run it whenever you change the documents or the embedding model.
The database is saved in ./chroma_db (ignored by Git).
"""

from pathlib import Path

import chromadb

from embeddings import MODEL_NAME, embed_passages
from load_docs import load_chunks

DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION = "clinic_docs"


def main() -> None:
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Start fresh each time so old chunks never linger after edits.
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine", "embedding_model": MODEL_NAME},
    )

    vectors = embed_passages([c.text_for_search for c in chunks])

    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    print(f"Stored {collection.count()} chunks in {DB_DIR} using {MODEL_NAME}.")


if __name__ == "__main__":
    main()

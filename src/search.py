"""
Step 6: test retrieval.

Ask one question:
    python src/search.py "How long should I fast before a cholesterol test?"

Or run the built-in test questions (English + Arabic):
    python src/search.py

Optional: only search one language
    python src/search.py "..." --lang ar
"""

import argparse
import sys
from pathlib import Path

import chromadb

from embeddings import embed_query
from load_docs import is_arabic, normalize_arabic

# Windows terminals sometimes can't print Arabic without this.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION = "clinic_docs"

# Each test question with the doc_id we EXPECT to see in the top results.
TEST_QUESTIONS = [
    ("How long should I fast before a cholesterol test?", "05"),
    ("Do you accept Falcon Mutual insurance?", "04"),
    ("Can I get an MRI at the clinic?", "06"),
    ("What happens if I miss my appointment?", "03"),
    ("I have chest pain, what should I do?", "12"),
    ("كم ساعة يجب أن أصوم قبل تحليل الدهون؟", "05"),
    ("هل تقبلون تأمين فالكون؟", "04"),
    ("هل يمكنني طلب الأدوية إلى المنزل؟", "08"),
    ("ما هي ساعات العمل يوم الجمعة؟", "01"),
    ("هل توجد استشارة عن بعد لطفل عمره ستة أشهر؟", "09"),
]


def search(collection, question: str, k: int = 3, lang: str | None = None):
    query = normalize_arabic(question) if is_arabic(question) else question
    where = {"language": lang} if lang else None
    return collection.query(
        query_embeddings=[embed_query(query)],
        n_results=k,
        where=where,
    )


def print_results(question: str, results) -> list[str]:
    print(f"\nQ: {question}")
    doc_ids = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        score = 1 - results["distances"][0][i]  # cosine similarity
        snippet = results["documents"][0][i].replace("\n", " ")[:110]
        doc_ids.append(meta["doc_id"])
        print(f"  {i + 1}. [{meta['doc_id']}] {meta['title']} > {meta['section']}  (score {score:.2f})")
        print(f"     {snippet}...")
    return doc_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="Question to search for")
    parser.add_argument("--k", type=int, default=3, help="Number of results")
    parser.add_argument("--lang", choices=["en", "ar"], help="Only search one language")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(COLLECTION)

    if args.question:
        print_results(args.question, search(collection, args.question, args.k, args.lang))
        return

    # No question given: run the test set and report a simple hit rate.
    hits = 0
    for question, expected in TEST_QUESTIONS:
        found = print_results(question, search(collection, question, args.k, args.lang))
        ok = any(d.endswith(expected) for d in found)  # EN-05 or AR-05 both count
        hits += ok
        print("  ->", "HIT" if ok else f"MISS (expected document {expected})")
    print(f"\nRetrieval hit rate @ {args.k}: {hits}/{len(TEST_QUESTIONS)}")


if __name__ == "__main__":
    main()

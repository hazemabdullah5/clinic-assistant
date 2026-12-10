"""
Step 1-4 of the pipeline: load documents, normalize Arabic, split into chunks.

Each Markdown file in data/en and data/ar has YAML front matter (doc_id, title,
language, ...) followed by the content. We split every document on its "## "
headings so each chunk is one self-contained section (e.g. "Fasting tests").
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Arabic normalization
# ---------------------------------------------------------------------------
# Arabic can write the same word in several ways (with/without diacritics,
# different alef forms, ة vs ه ...). Normalizing makes keyword search and
# comparisons more reliable. We keep the ORIGINAL text for display and use the
# normalized copy only for matching.

_DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰ]")  # tashkeel
_TATWEEL = "ـ"  # ـ  (stretching character)


def normalize_arabic(text: str) -> str:
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)  # unify alef forms
    text = text.replace("ى", "ي")       # alef maqsura -> ya
    text = text.replace("ة", "ه")       # ta marbuta -> ha
    return text


def is_arabic(text: str) -> bool:
    """True if the text contains Arabic letters (used to detect query language)."""
    return bool(re.search(r"[؀-ۿ]", text))


# ---------------------------------------------------------------------------
# Loading and chunking
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str          # e.g. "EN-05#2"
    text: str              # original text shown to users and the LLM
    text_for_search: str   # title + section + text, normalized if Arabic
    metadata: dict = field(default_factory=dict)


def parse_file(path: Path) -> tuple[dict, str]:
    """Split a Markdown file into (front matter dict, body text)."""
    raw = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No front matter found in {path}")
    meta = yaml.safe_load(match.group(1))
    meta["last_updated"] = str(meta.get("last_updated", ""))
    return meta, match.group(2).strip()


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split on '## ' headings. Text before the first heading becomes 'Overview'."""
    sections = []
    current_heading, current_lines = "Overview", []
    for line in body.splitlines():
        if line.startswith("## "):
            if "".join(current_lines).strip():
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading, current_lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue  # document title is already in the metadata
        else:
            current_lines.append(line)
    if "".join(current_lines).strip():
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return sections


def load_chunks(data_dir: Path = DATA_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(data_dir.glob("*/*.md")):
        meta, body = parse_file(path)
        for i, (heading, text) in enumerate(split_sections(body), start=1):
            # Prefixing title + heading gives each chunk context on its own,
            # e.g. "Preparing for Laboratory Tests > Fasting tests".
            search_text = f"{meta['title']} > {heading}\n{text}"
            if meta["language"] == "ar":
                search_text = normalize_arabic(search_text)
            chunks.append(
                Chunk(
                    chunk_id=f"{meta['doc_id']}#{i}",
                    text=text,
                    text_for_search=search_text,
                    metadata={
                        "doc_id": meta["doc_id"],
                        "pair": meta.get("pair", ""),
                        "title": meta["title"],
                        "section": heading,
                        "language": meta["language"],
                        "category": meta.get("category", ""),
                        "last_updated": meta["last_updated"],
                        "source_file": f"{path.parent.name}/{path.name}",
                    },
                )
            )
    return chunks


if __name__ == "__main__":
    # Quick check: python src/load_docs.py
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {DATA_DIR}")
    for c in chunks[:3]:
        print(f"\n[{c.chunk_id}] {c.metadata['title']} > {c.metadata['section']}")
        print(c.text[:150], "...")

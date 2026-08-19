"""Step 4: embed chunks.json into a persistent ChromaDB vector store.

- Reads the chunks produced by build_db.py.
- Embeds each chunk with Ollama's nomic-embed-text (no API key, runs locally).
- Stores text + metadata (university, level, year, doc_type, source) in a
  persistent collection at chroma_db/.
- Rebuilds the collection from scratch on every run, so it always matches
  the current chunks.json (idempotent, no stale/duplicate vectors).

Requires Ollama running with the nomic-embed-text model pulled:
    ollama pull nomic-embed-text
"""
import hashlib
import json
import sys

import chromadb

import config
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

COLLECTION_NAME = "university_fees"


def load_chunks() -> list[dict]:
    path = config.BASE_DIR / "chunks.json"
    if not path.exists():
        print("chunks.json not found. Run build_db.py first.")
        sys.exit(1)
    return json.loads(path.read_text(encoding="utf-8"))


def enriched_text(chunk: dict) -> str:
    """Prepend identifying context so the embedding carries it.

    Bare OCR tables (e.g. '| ENGINEERING | 136 | ... |') embed poorly: they lack
    words like university/tuition/year, so queries rank prose-heavy docs first.
    Adding a context header fixes retrieval and also helps the LLM cite sources.

    For tuition chunks, also extract the program name and fee values so the
    embedding vector carries the key search terms.
    """
    name = config.UNIVERSITY_NAMES.get(chunk["university"], chunk["university"])
    context = {
        "University": name,
        "Level": chunk.get("level", ""),
        "Academic year": chunk.get("year", ""),
        "Document type": chunk.get("doc_type", ""),
    }
    prefix = " | ".join(f"{k}: {v}" for k, v in context.items() if v)

    # For tuition table rows, extract the program name and fee keywords
    # from the first data row to enrich the embedding.
    text = chunk["text"]
    extra = ""
    if chunk.get("doc_type") == "tuition":
        extra = _tuition_keywords(text)

    if extra:
        return f"{prefix}\n{extra}\n\n{text}"
    return f"{prefix}\n\n{text}"


def _tuition_keywords(text: str) -> str:
    """Extract program name and fee keywords from a tuition table chunk.

    Looks for the first data row after the header and pulls out the program
    name, USD amount, and LBP amount so the embedding carries those terms.
    """
    lines = text.splitlines()
    header_done = False
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        if not header_done:
            # This is the header line - skip it
            header_done = True
            continue
        # First data row: extract cells
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if not cells or not cells[0]:
            continue
        program = cells[0].strip()
        if not program or program.lower() in ("---", "program", "fee title"):
            continue
        # Collect fee-related keywords from the row
        fees = []
        for c in cells[1:]:
            c_clean = c.strip()
            if not c_clean:
                continue
            if "USD" in c_clean.upper() or "$" in c_clean:
                fees.append("USD")
            if "LBP" in c_clean.upper() or "lbp" in c_clean.lower():
                fees.append("LBP")
            if "EUR" in c_clean.upper():
                fees.append("EUR")
        fee_str = " ".join(set(fees)) if fees else ""
        parts = [f"Program: {program}"]
        if fee_str:
            parts.append(f"Currency: {fee_str}")
        return " | ".join(parts)
    return ""


def chunk_id(chunk: dict) -> str:
    """Deterministic id so re-runs map to stable vectors."""
    return hashlib.sha1(enriched_text(chunk).encode("utf-8")).hexdigest()[:16]


def main() -> None:
    chunks = load_chunks()
    if not chunks:
        print("No chunks to embed.")
        sys.exit(1)

    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)

    # Rebuild the collection so the store always matches chunks.json.
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    existing = [c for c in client.list_collections() if c.name == COLLECTION_NAME]
    if existing:
        client.delete_collection(COLLECTION_NAME)
        print(f"Removed existing collection '{COLLECTION_NAME}' (rebuild).")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    documents = [
        Document(
            page_content=enriched_text(chunk),
            metadata={
                "university": chunk["university"],
                "level": chunk["level"],
                "year": chunk["year"],
                "doc_type": chunk["doc_type"],
                "source": chunk["source"],
            },
        )
        for chunk in chunks
    ]

    print(f"Embedding {len(documents)} chunks with {config.EMBED_MODEL} ...")
    BATCH = 32
    for start in range(0, len(documents), BATCH):
        batch = documents[start : start + BATCH]
        ids = [chunk_id(chunk) for chunk in chunks[start : start + BATCH]]
        vector_store.add_documents(batch, ids=ids)
        print(f"  embedded {start + len(batch)}/{len(documents)}")
    print(f"Collection '{COLLECTION_NAME}' ready with {vector_store._collection.count()} vectors at {config.CHROMA_DIR}")

    # Sanity check: similarity search for a typical question.
    q = "tuition fee per credit for engineering at BAU in USD"
    hits = vector_store.similarity_search_with_score(q, k=3)
    print("\nSample query:", q)
    for doc, score in hits:
        print(f"  [{score:.3f}] {doc.metadata['university']} {doc.metadata['doc_type']} :: {doc.page_content[:90]!r}")


if __name__ == "__main__":
    main()

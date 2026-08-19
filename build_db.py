"""Step 3: chunk normalized markdown docs into table-aware chunks with metadata."""
import json
import re
from pathlib import Path

import config


def parse_meta(text: str) -> tuple[dict, str]:
    """Split front-matter metadata from body."""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            meta = {}
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            return meta, parts[2]
    return {}, text


def split_sections(body: str) -> list[str]:
    """Split body into sections at markdown headings."""
    lines = body.splitlines()
    sections = []
    current = []
    for line in lines:
        if re.match(r"^#{1,6}\s", line) and current:
            sections.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        sections.append("\n".join(current))
    return [s for s in sections if s.strip()]


def chunk_section(section: str) -> list[str]:
    """Split one section into chunks, keeping table rows intact.

    Tuition tables are split into per-row chunks, each carrying the table
    header so the LLM can interpret columns for that specific program.
    """
    lines = section.splitlines()
    blocks = []  # each block: list of lines that must stay together
    current_block: list[str] = []
    in_table = False

    def flush():
        nonlocal current_block
        if current_block:
            blocks.append(current_block)
            current_block = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            if not in_table:
                flush()
                in_table = True
            current_block.append(line)
        else:
            if in_table:
                flush()
                in_table = False
            current_block.append(line)
            if stripped:
                flush()  # each paragraph is its own block

    if in_table:
        flush()
    else:
        flush()

    # Detect if this section contains a tuition table and split into per-row
    # chunks, each carrying the header row(s) so the LLM can interpret columns.
    table_row_blocks = _tuition_table_blocks(blocks)

    # merge non-table blocks into chunks sized near CHUNK_SIZE
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for i, block in enumerate(blocks):
        if i in table_row_blocks:
            # Flush buffer before inserting table row chunk
            if buf:
                chunks.append("\n".join(buf))
                buf, buf_len = [], 0
            chunks.append("\n".join(block))
            continue
        block_text = "\n".join(block)
        if buf_len + len(block_text) <= config.CHUNK_SIZE and buf:
            buf.append(block_text)
            buf_len += len(block_text) + 1
            continue
        if buf:
            chunks.append("\n".join(buf))
        # oversized single block -> hard split with overlap
        if len(block_text) > config.CHUNK_SIZE:
            chunks.extend(hard_split(block_text))
            buf, buf_len = [], 0
        else:
            buf, buf_len = [block_text], len(block_text)
    if buf:
        chunks.append("\n".join(buf))
    return chunks


_TUITION_HEADER_RE = re.compile(
    r"(?:per\s+credit|fee\s+per|tuition\s+per|cost\s+of\s+credit|"
    r"usd|lbp|us\s+dollars|lebanese\s+pounds|aed|euros)",
    re.IGNORECASE,
)


def _is_tuition_table(blocks: list[list[str]]) -> bool:
    """True when the first block is a table header containing fee keywords."""
    if not blocks:
        return False
    header = " ".join(blocks[0]).lower()
    return bool(_TUITION_HEADER_RE.search(header))


def _tuition_table_blocks(blocks: list[list[str]]) -> set[int]:
    """Identify blocks that are tuition table data rows.

    Returns the set of block indices that should be emitted as individual
    per-row chunks, each prepended with the header row(s).
    """
    result: set[int] = set()
    if not blocks or len(blocks) < 2:
        return result

    # Find the first table-header block(s): a block of consecutive | rows
    # where the content mentions fee/tuition keywords.
    header_end = -1
    for i, block in enumerate(blocks):
        text = "\n".join(block)
        if not text.strip().startswith("|"):
            break
        if _TUITION_HEADER_RE.search(text):
            header_end = i
        else:
            break

    if header_end < 0:
        return result

    header_lines = []
    for b in blocks[:header_end + 1]:
        header_lines.extend(b)
    header_text = "\n".join(header_lines)

    # All subsequent table blocks are per-program data rows.
    for i in range(header_end + 1, len(blocks)):
        block = blocks[i]
        text = "\n".join(block)
        if not text.strip().startswith("|"):
            continue
        # Skip separator lines like |---|---|
        if re.match(r"^\|[\s\-:|]+\|$", text.strip()):
            continue
        # Prepend header to each data row
        result.add(i)
        blocks[i] = header_lines + block

    return result


def hard_split(text: str) -> list[str]:
    """Split a single long block on line boundaries with overlap."""
    lines = text.splitlines()
    chunks = []
    cur = []
    cur_len = 0
    for line in lines:
        if cur_len + len(line) > config.CHUNK_SIZE and cur:
            chunks.append("\n".join(cur))
            overlap = []
            ol = 0
            for prev in reversed(cur):
                if ol + len(prev) > config.CHUNK_OVERLAP:
                    break
                overlap.insert(0, prev)
                ol += len(prev) + 1
            cur = overlap
            cur_len = ol
        cur.append(line)
        cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def build_chunks() -> list[dict]:
    chunks = []
    for path in sorted(config.DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta, body = parse_meta(text)
        meta["university"] = meta.get("university", "unknown")
        doc_chunks = []
        for section in split_sections(body):
            for chunk in chunk_section(section):
                if not chunk.strip():
                    continue
                doc_chunks.append(
                    {
                        "text": chunk.strip(),
                        "university": meta["university"],
                        "level": meta.get("level", "both"),
                        "year": meta.get("year", ""),
                        "doc_type": meta.get("doc_type", "catalog"),
                        "source": meta.get("source", ""),
                    }
                )
        chunks.extend(_merge_small_chunks(doc_chunks))
    return chunks


def _merge_small_chunks(chunks: list[dict]) -> list[dict]:
    """Merge consecutive small chunks from the same doc into ~CHUNK_SIZE blocks."""
    merged: list[dict] = []
    buf: dict | None = None
    for c in chunks:
        if buf is None:
            buf = dict(c)
            continue
        if len(buf["text"]) < config.CHUNK_SIZE // 2 and len(buf["text"]) + len(c["text"]) <= config.CHUNK_SIZE:
            buf["text"] = buf["text"] + "\n\n" + c["text"]
        else:
            merged.append(buf)
            buf = dict(c)
    if buf:
        merged.append(buf)
    return merged


def main() -> None:
    chunks = build_chunks()
    out = config.BASE_DIR / "chunks.json"
    out.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    sizes = [len(c["text"]) for c in chunks]
    print(f"{len(chunks)} chunks -> {out}")
    print(f"size: min={min(sizes)} median={sorted(sizes)[len(sizes)//2]} max={max(sizes)}")
    by_uni = {}
    for c in chunks:
        by_uni[c["university"]] = by_uni.get(c["university"], 0) + 1
    print("per university:", dict(sorted(by_uni.items())))


if __name__ == "__main__":
    main()

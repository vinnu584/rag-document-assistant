"""Download a corpus of Python Enhancement Proposals (PEPs) and split them into chunks.

Each PEP is split by section heading, then into overlapping word windows, so every chunk
keeps its source (PEP number, title, section) for citations.

Usage:
    python src/ingest.py
"""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "peps"
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
BASE_URL = "https://raw.githubusercontent.com/python/peps/main/peps/pep-{:04d}.rst"

PEPS = [
    8,
    20,
    257,
    484,
    492,
    498,
    526,
    557,
    570,
    572,
    584,
    585,
    586,
    589,
    594,
    604,
    616,
    618,
    634,
    635,
    636,
    654,
    673,
    695,
    701,
    703,
    3107,
]
CHUNK_WORDS = 220
OVERLAP_WORDS = 50


def download(numbers=PEPS) -> list[Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for n in numbers:
        path = RAW_DIR / f"pep-{n:04d}.rst"
        if not path.exists():
            try:
                urllib.request.urlretrieve(BASE_URL.format(n), path)
            except urllib.error.HTTPError as e:
                print(f"  skipped PEP {n}: {e}")
                continue
        paths.append(path)
    return paths


def parse_pep(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (title, [(section_heading, section_text), ...]) for a reStructuredText PEP."""
    header, _, body = text.partition("\n\n")
    title_match = re.search(r"^Title:\s*(.+)$", header, flags=re.M)
    title = title_match.group(1).strip() if title_match else "Untitled"

    lines = body.splitlines()
    sections, current, buf = [], "Introduction", []
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # an RST heading is a text line underlined by =, -, ~ or ^ of at least the same length
        if line.strip() and re.fullmatch(r"[=\-~^]{3,}", nxt.strip() or "x") and len(nxt.strip()) >= len(line.strip()):
            if buf:
                sections.append((current, "\n".join(buf)))
            current, buf = line.strip(), []
        elif re.fullmatch(r"[=\-~^]{3,}", line.strip()):
            continue  # underline of the heading we just handled
        else:
            buf.append(line)
    if buf:
        sections.append((current, "\n".join(buf)))
    return title, sections


def clean(text: str) -> str:
    text = re.sub(r"^\.\. .*$", "", text, flags=re.M)  # RST directives / comments
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", text)  # `link text <url>`_
    text = re.sub(r":[a-z]+:`([^`]+)`", r"\1", text)  # :pep:`8`, :func:`zip`
    text = text.replace("``", "")
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(text: str, size=CHUNK_WORDS, overlap=OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - overlap, step)]


def build_chunks(paths) -> list[dict]:
    chunks = []
    for path in paths:
        number = int(re.search(r"pep-(\d+)", path.name).group(1))
        title, sections = parse_pep(path.read_text(encoding="utf-8"))
        for heading, text in sections:
            heading = heading.replace("``", "")
            if heading.lower() in {"copyright", "references", "footnotes", "acknowledgements", "acknowledgments"}:
                continue
            for piece in chunk_words(clean(text)):
                if len(piece.split()) < 15:
                    continue
                chunks.append(
                    {
                        "id": f"pep{number}-{len(chunks)}",
                        "pep": number,
                        "title": title,
                        "section": heading,
                        "text": piece,
                    }
                )
    return chunks


def main():
    paths = download()
    chunks = build_chunks(paths)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(paths)} PEPs -> {len(chunks)} chunks written to {CHUNKS_PATH}")


if __name__ == "__main__":
    main()

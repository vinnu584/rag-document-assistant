# Data

| | |
|---|---|
| **Corpus** | 27 Python Enhancement Proposals (PEPs) |
| **Source** | Official [python/peps](https://github.com/python/peps) repository |
| **Licence** | PEPs are placed in the public domain or under CC0-1.0 |
| **Files** | `peps/*.rst` (raw reStructuredText) and `chunks.jsonl` (936 processed chunks) |

`src/ingest.py` downloads the PEPs and rebuilds `chunks.jsonl`. Each chunk has these fields:

| Field | Description |
|---|---|
| `id` | Unique chunk id |
| `pep` | PEP number |
| `title` | PEP title |
| `section` | Section heading the chunk comes from |
| `text` | Cleaned chunk text (~220 words, 50-word overlap with the previous chunk) |

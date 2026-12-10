"""BM25 over wiki-18 with SQLite FTS5 (Okapi BM25, k1=1.2, b=0.75), as an independent lexical retriever.

build:  python bm25_fts5.py build   -> assets/bm25/wiki18_fts5.sqlite (rowid = wiki-18 passage id)
search: BM25.search(query, k) returns [(pid, score)], best first.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "assets/corpus/wiki18_100w"
DB = HERE / "assets/bm25/wiki18_fts5.sqlite"
STOPWORDS = frozenset("""a an and are as at be been but by did do does for from had has have he her his how i in is it its
of on or she that the their them they this to was were what when where which who whom whose why will with would you""".split())


def query_terms(text: str) -> list[str]:
    seen, out = set(), []
    for tok in re.findall(r"[0-9a-z]+", text.lower()):
        if tok not in STOPWORDS and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


class BM25:
    def __init__(self, db: Path = DB) -> None:
        self.conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, check_same_thread=False)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = query_terms(query)
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self.conn.execute(
            "SELECT rowid, bm25(passages) AS s FROM passages WHERE passages MATCH ? ORDER BY s LIMIT ?", (match, k)
        ).fetchall()
        return [(int(pid), -float(score)) for pid, score in rows]


def build(batch: int = 200_000) -> None:
    offsets = np.load(CORPUS / "offsets.npy", mmap_mode="r")
    blob = np.memmap(CORPUS / "contents.bin", dtype=np.uint8, mode="r")
    n = int(offsets.shape[0] - 1)
    DB.parent.mkdir(parents=True, exist_ok=True)
    tmp = DB.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    conn.executescript("""
        PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-4000000; PRAGMA temp_store=MEMORY;
        CREATE VIRTUAL TABLE passages USING fts5(body, content='', tokenize='unicode61 remove_diacritics 2');
    """)
    started = time.monotonic()
    for start in range(0, n, batch):
        end = min(n, start + batch)
        rel = offsets[start:end + 1] - offsets[start]
        rows = []
        data = bytes(blob[int(offsets[start]):int(offsets[end])])
        for i in range(end - start):
            text = data[int(rel[i]):int(rel[i + 1])].decode("utf-8", errors="replace")
            rows.append((start + i, text.replace('"', " ")))
        conn.executemany("INSERT INTO passages(rowid, body) VALUES (?, ?)", rows)
        conn.commit()
        print(f"Indexed {end:,}/{n:,} passages in {time.monotonic() - started:.0f}s", flush=True)
    conn.execute("INSERT INTO passages(passages) VALUES ('optimize')")
    conn.commit()
    conn.close()
    tmp.replace(DB)
    print(f"Built {DB} in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build",))
    args = parser.parse_args()
    build()

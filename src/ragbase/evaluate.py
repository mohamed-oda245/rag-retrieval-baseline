from __future__ import annotations

import json
import sys
from pathlib import Path

from .bm25 import BM25

DATA = Path(__file__).resolve().parents[2] / "data"


def load(data: Path = DATA):
    docs = [json.loads(l) for l in (data / "passages.jsonl").read_text().splitlines() if l.strip()]
    qs = [json.loads(l) for l in (data / "questions.jsonl").read_text().splitlines() if l.strip()]
    return docs, qs


def evaluate(k: int = 3, data: Path = DATA) -> dict:
    docs, qs = load(data)
    index = BM25([(d["id"], d["text"]) for d in docs])
    hits, rr = 0, 0.0
    for q in qs:
        ranked = [d for d, _ in index.search(q["question"], k=len(docs))]
        pos = ranked.index(q["gold"]) + 1
        hits += pos <= k
        rr += 1.0 / pos
    n = len(qs)
    return {"questions": n, "passages": len(docs), f"recall@{k}": round(hits / n, 3), "mrr": round(rr / n, 3)}


if __name__ == "__main__":
    print(json.dumps(evaluate(int(sys.argv[1]) if len(sys.argv) > 1 else 3), indent=2))

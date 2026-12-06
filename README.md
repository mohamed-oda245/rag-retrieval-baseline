# Retrieval Baseline

Okapi BM25 search over a small support corpus, with the harness that scores it, so a change to the index gets measured instead of argued about. Built as the starting point for retrieval-augmented answering.

**5 tests**, and a score anyone can reproduce on the 16 invented questions: recall@1 0.938, recall@3 1.0, MRR 0.958.

> **Synthetic sample data, and a scaffold, not a result.** `data/` holds 16 invented telecom support passages and 16 invented questions, written for this repo. The scores below are on that toy set and say nothing about a real benchmark. No competition data is included, and this is not a competition submission.

## Run it

```bash
git clone https://github.com/mohamed-oda245/rag-retrieval-baseline
cd rag-retrieval-baseline
pip install -e ".[dev]"
python -m ragbase.evaluate 3     # recall@3 and MRR on the sample set
pytest -q                        # 5 tests
```

Sample output (k=3): `recall@3 1.0, mrr 0.958`. At k=1 recall is 0.938.

## What is in it

- `src/ragbase/bm25.py`: BM25 implemented from scratch, deterministic tie-breaking.
- `src/ragbase/evaluate.py`: loads `data/passages.jsonl` and `data/questions.jsonl` (one JSON object per line), reports recall@k and MRR.
- `tests/`: tokenizer, ranking, length normalisation, determinism, and a quality floor on the sample set.

## Using your own corpus

Replace the two JSONL files (`{"id","text"}` for passages, `{"question","gold"}` for questions) and run the same command. The next steps for a real project are a dense retriever or reranker and an answer-generation step; those are not in this repo.

## License

MIT

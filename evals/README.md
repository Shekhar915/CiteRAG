# Evaluation

`golden.jsonl` holds one question per line, with the document and the exact
text a retrieved chunk must contain to count as a hit:

```json
{"question": "How much does express shipping cost?", "source": "shipping_guide.md", "evidence": "costs 12 EUR"}
```

The documents the questions refer to are in `corpus/`.

## Run

```bash
python -m citerag.evaluation                 # offline, deterministic embedder
python -m citerag.evaluation --gemini        # real Gemini embeddings (needs GEMINI_API_KEY)
python -m citerag.evaluation --min-hit-rate 0.9 --min-mrr 0.7
python -m citerag.evaluation --output report.json   # also save the report as JSON
```

Reported metrics:

- **Hit rate @k**: share of questions whose evidence passage is in the top k.
- **MRR**: mean of 1/rank of the first relevant passage (a miss counts as 0).

Exit status: 0 on pass, 1 below a threshold, 2 when the corpus folder is missing.
The command exits with status 1 when either metric is below its threshold, and
CI runs it on every push, so a retrieval regression fails the build.

## What this does and does not measure

The offline run uses a hashing bag-of-words embedder, so it checks the whole
retrieval path (chunking, BM25, fusion, ranking) without network access. It does
not measure answer faithfulness or relevance, which need a judge model and are
not implemented yet. Treat the offline numbers as a regression guard, not as a
quality claim about Gemini embeddings; use `--gemini` for that.

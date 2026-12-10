# similarity-experiment

The data and scripts behind the article "Semantic similarity is not correctness: what embeddings cannot tell apart". 36 reference sentences, each with a paraphrase, a formatting variant and hand-written wrong copies (negation, entity swap, number change, omission, hallucinated addition, role swap), scored with four embedding models.

## Files
- `PROTOCOL.md` and `FREEZE-HASHES.txt`: the question, data rules, models, metrics and decision rules, written before any embedding ran. The hashes are of the files at the time of freezing (a correction about the number of role-swap references was appended before any run).
- `scripts/build_pairs.py`: the sentences and the checks that each defect is present. `data/pairs.json` is its output.
- `data/texts.json`, `data/embeddings.json`: the 294 unique texts and their normalised vectors for MiniLM-L6-v2, bge-small-en-v1.5, e5-small-v2 (with the "query: " prefix) and OpenAI text-embedding-3-small. `scripts/embed_model.mjs` makes the local ones (needs `@huggingface/transformers`), `scripts/embed_openai.py` the OpenAI ones (needs a key in the environment).
- `scripts/analyze.py` rebuilds every table; `results/results.txt` is its output.

## Reproduce
```bash
python3 scripts/analyze.py     # from the repository root; no keys needed
```

## Notes on honesty
The hybrid check has two versions. The first had a bug (it lost the entities of upper-cased text); the second was written after seeing the first one's results and is marked as post hoc in the output. Thresholds are chosen on a dev half of the references and reported on the other half (18 each), so intervals are wide.

## Limits
One author wrote both the paraphrases and the wrong copies (no independent writer). The paraphrases change more words (median word overlap with the reference 0.43) than the wrong copies, which are minimal edits (0.77), and similarity tracks word overlap (rank correlation about 0.55 for all four models): see `scripts/overlap.py` and `results/overlap.txt`. A second author and overlap-matched pairs are the next step. Short English sentences, hand-written defects, four embedding models, one rule for picking a threshold, no human labels.

## Licence
Code MIT (`LICENSE`), data CC BY 4.0 (`LICENSE-DATA`).

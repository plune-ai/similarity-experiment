# Protocol: Semantic similarity is not correctness (frozen before any embedding is run)

Written 2026-12-10 by Kira. Pairs are (approved reference answer, candidate). Truth is by construction.

## Questions
Q1. Which kinds of change does embedding similarity fail to separate from harmless rewording?
Q2. Does a stronger or different embedding model fix that?
Q3. Does a simple fix (compare numbers and named entities separately, then similarity for the rest) help?

## Data
`build_pairs.py` (hand-written reference sentences, 36 of them across technical, finance and general domains; each with a harmless rewording and one candidate per defect type). Defect types, one candidate per reference where applicable:
- **negation** (a claim is negated), **entity swap** (a named thing replaced by another of the same kind), **number change** (a number replaced by a different one), **omission** (the key fact removed, the rest kept), **hallucinated addition** (a false extra claim appended), **role swap** (subject and object exchanged; only 8 references allow it, so it is reported with that small n).
- Harmless: **paraphrase** (different wording, same claims) and **formatting** (case and punctuation, made by script). Reordering was dropped before any run: it is hard to guarantee that the claims stay the same.
Truth: harmless candidates should pass; all defect candidates should fail. Candidates are written by hand to be unambiguous, then checked by a script that confirms the defect is present (the changed token or number exists in the candidate and not in the reference). No model writes the truth.

## Embedding models (fixed list)
1. `Xenova/all-MiniLM-L6-v2` (the model Plune's `semantic-similarity` uses).
2. `Xenova/bge-small-en-v1.5`.
3. `Xenova/e5-small-v2` (with the standard "query: " prefix).
4. OpenAI `text-embedding-3-small`.
Similarity is the cosine of the embeddings. If a model cannot be loaded, it is dropped and the fact is reported.

## Metrics
Per model and defect type: AUC of similarity separating harmless from that defect; the share of defects above the model's best single threshold for all defects together; false alarms on harmless at that threshold. The best threshold is chosen on a 50% dev split of the references and reported on the other 50%.
For Q3: a hybrid check that fails when the multiset of numbers or capitalised entities differs between reference and candidate, otherwise falls back to similarity at the dev-chosen threshold.
Intervals: 95% bootstrap over references.

## Decision rules written beforehand
- "A model fixes it" only if on the test half its misses on negation AND entity swap are both below 20% at a false-alarm rate below 10%. Otherwise "no".
- Report each defect type separately; do not average them.

## Limits to state
Short English sentences, hand-written defects, four embedding models, one language. No human labels.

## Correction (before any run)
Role swap has 6 references (not 8): only those where exchanging subject and object changes the meaning. Reported with n = 6.

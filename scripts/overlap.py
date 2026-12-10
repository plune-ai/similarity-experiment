"""Answers a reviewer's question: do the harmless rewordings and the wrong copies differ in how many words they keep from the reference?
Run from the repository root:  python3 scripts/overlap.py   (no keys needed)"""
import json, re, statistics as st, collections
rows = json.load(open('data/pairs.json')); E = json.load(open('data/embeddings.json')); idx = {t: i for i, t in enumerate(E['texts'])}
models = list(E['vectors'])
tok = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
def jac(a, b): A, B = tok(a), tok(b); return len(A & B) / len(A | B)
for r in rows:
    r['jac'] = jac(r['reference'], r['candidate'])
    r['sim'] = {m: sum(x * y for x, y in zip(E['vectors'][m][idx[r['reference']]], E['vectors'][m][idx[r['candidate']]])) for m in models}
def spearman(x, y):
    rk = lambda v: [sorted(v).index(a) + (v.count(a) - 1) / 2 for a in v]
    rx, ry = rk(x), rk(y); mx, my = st.mean(rx), st.mean(ry)
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sum((a - mx) ** 2 for a in rx) ** .5 * sum((b - my) ** 2 for b in ry) ** .5)
print('median word overlap (Jaccard of word sets) with the reference, by kind:')
for k in ['format', 'para', 'neg', 'ent', 'num', 'omit', 'add', 'role']:
    xs = [r['jac'] for r in rows if r['kind'] == k]; print(f"  {k:7s} n={len(xs):2d} median {st.median(xs):.2f}")
print('rank correlation between word overlap and similarity (all candidates):')
for m in models: print(f"  {m:32s} {spearman([r['jac'] for r in rows], [r['sim'][m] for r in rows]):.2f}")
para = [r for r in rows if r['kind'] == 'para']; dm = [r for r in rows if r['kind'] in ('neg', 'ent', 'num', 'add', 'role')]; m = 'MiniLM-L6-v2'
lo = sorted(para, key=lambda r: r['sim'][m])[:9]; hi = sorted(para, key=lambda r: -r['sim'][m])[:9]
print(f"MiniLM: the 9 lowest-similarity paraphrases keep median overlap {st.median(r['jac'] for r in lo):.2f}, the 9 highest {st.median(r['jac'] for r in hi):.2f}")
top = sorted(dm, key=lambda r: -r['sim'][m])[:20]
print('MiniLM: kinds among the 20 wrong copies with the highest similarity:', dict(collections.Counter(r['kind'] for r in top)), f"| their median overlap {st.median(r['jac'] for r in top):.2f}")
print(f"median overlap: paraphrases {st.median(r['jac'] for r in para):.2f} | wrong copies (negation, entity, number, addition, role) {st.median(r['jac'] for r in dm):.2f}")

# Rebuilds every table of the article. Run from the repository root:  python3 scripts/analyze.py   (no keys needed)
import json, random, re, math, collections, sys
rows = json.load(open('data/pairs.json')); E = json.load(open('data/embeddings.json')); idx = {t: i for i, t in enumerate(E['texts'])}
models = list(E['vectors'].keys())
for r in rows:
    r['sim'] = {m: sum(a * b for a, b in zip(E['vectors'][m][idx[r['reference']]], E['vectors'][m][idx[r['candidate']]])) for m in models}
DEFECTS = ['neg', 'ent', 'num', 'omit', 'add', 'role']
def auc(pos, neg):  # probability that a harmless pair has higher similarity than a defect pair
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
rng = random.Random(20261210); refs = sorted({r['i'] for r in rows}); rng.shuffle(refs); dev = set(refs[:len(refs) // 2]); test = set(refs[len(refs) // 2:])
harmless = lambda r: r['kind'] in ('para', 'format')
print('references', len(refs), '| dev', len(dev), '| test', len(test))
print('\nAUC: harmless (paraphrase + formatting) vs each defect  [and harmless = paraphrase only]')
print(f"{'model':32s} " + ' '.join(f"{d:>6s}" for d in DEFECTS))
for m in models:
    h = [r['sim'][m] for r in rows if harmless(r)]; hp = [r['sim'][m] for r in rows if r['kind'] == 'para']
    print(f"{m:32s} " + ' '.join(f"{auc(h,[r['sim'][m] for r in rows if r['kind']==d]):6.2f}" for d in DEFECTS) + "   | para only: " + ' '.join(f"{auc(hp,[r['sim'][m] for r in rows if r['kind']==d]):.2f}" for d in DEFECTS))
def best_threshold(m, pool):
    cands = sorted({r['sim'][m] for r in pool}); best = (-1, 0)
    for t in cands:
        # pass if sim >= t; balanced accuracy: harmless should pass, defects should fail
        hs = [r for r in pool if harmless(r)]; ds = [r for r in pool if not harmless(r)]
        ba = (sum(r['sim'][m] >= t for r in hs) / len(hs) + sum(r['sim'][m] < t for r in ds) / len(ds)) / 2
        if ba > best[0]: best = (ba, t)
    return best[1]
def rate(rs, f): return sum(map(f, rs)) / len(rs) if rs else float('nan')
def boot(rs_by_ref, fn, reps=2000):
    keys = list(rs_by_ref); vals = []
    for _ in range(reps):
        s = [rs_by_ref[k] for k in (keys[rng.randrange(len(keys))] for _ in keys)]
        flat = [r for g in s for r in g]; v = fn(flat)
        if v == v: vals.append(v)
    vals.sort(); return vals[int(.025 * len(vals))], vals[int(.975 * len(vals))]
test_rows = [r for r in rows if r['i'] in test]; by_ref = collections.defaultdict(list)
for r in test_rows: by_ref[r['i']].append(r)
print('\nTEST half at the threshold chosen on the dev half (misses: defect passes; false alarm: harmless fails)')
res = {}
for m in models:
    t = best_threshold(m, [r for r in rows if r['i'] in dev]); res[m] = t
    fa = lambda rs, m=m, t=t: rate([r for r in rs if harmless(r)], lambda r: r['sim'][m] < t)
    line = f"{m:32s} thr {t:.3f} | false alarm {100*fa(test_rows):4.0f}%"
    for d in DEFECTS:
        f = lambda rs, d=d, m=m, t=t: rate([r for r in rs if r['kind'] == d], lambda r: r['sim'][m] >= t)
        lo, hi = boot(by_ref, f); line += f" | {d} miss {100*f(test_rows):3.0f}% ({100*lo:.0f}-{100*hi:.0f})"
    print(line)
print('\nDecision rule: a model "fixes it" only if misses on negation AND entity swap are both < 20% with false alarms < 10% on the test half:')
for m in models:
    t = res[m]; fa = rate([r for r in test_rows if harmless(r)], lambda r: r['sim'][m] < t)
    mn = rate([r for r in test_rows if r['kind'] == 'neg'], lambda r: r['sim'][m] >= t); me = rate([r for r in test_rows if r['kind'] == 'ent'], lambda r: r['sim'][m] >= t)
    print(f"  {m:32s} negation miss {100*mn:.0f}%, entity miss {100*me:.0f}%, false alarm {100*fa:.0f}% -> {'yes' if mn < .2 and me < .2 and fa < .1 else 'no'}")
# hybrid: numbers and capitalised entities compared as sets, then similarity at the dev threshold
def nums(s): return sorted(re.findall(r"\d+(?:[.,:]\d+)?", s))
def ents(s):
    toks = re.findall(r"[A-Za-z0-9]+", s); out = []
    for k, w in enumerate(toks):
        if w[0].isupper() and k > 0 and not w.isupper(): out.append(w.lower())
    return sorted(out)
def hybrid_pass(r, m, t): return nums(r['reference']) == nums(r['candidate']) and ents(r['reference']) == ents(r['candidate']) and r['sim'][m] >= t
print('\nHYBRID (numbers and capitalised entities must match, then similarity >= dev threshold), TEST half:')
for m in models:
    t = res[m]; hs = [r for r in test_rows if harmless(r)]
    line = f"{m:32s} false alarm {100*rate(hs, lambda r: not hybrid_pass(r, m, t)):4.0f}%"
    for d in DEFECTS: line += f" | {d} miss {100*rate([r for r in test_rows if r['kind']==d], lambda r: hybrid_pass(r, m, t)):3.0f}%"
    print(line)
print('\nMedian similarity by kind (all references):')
for m in models:
    print(f"  {m:32s} " + ' '.join(f"{k}={sorted(r['sim'][m] for r in rows if r['kind']==k)[len([x for x in rows if x['kind']==k])//2]:.3f}" for k in ['format','para','neg','ent','num','omit','add','role']))

# HYBRID v2 (written after v1 showed a case bug: upper-cased formatting variants lost their capitalised entities). Reported next to v1.
NUMWORDS = {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'twice', 'half', 'second', 'third', 'double', 'doubled', 'hundred'}
def req_tokens(s):
    toks = re.findall(r"[A-Za-z0-9]+(?:[.:,][0-9]+)?", s); req = set()
    for k, w in enumerate(toks):
        if re.fullmatch(r"\d+(?:[.:,]\d+)?", w): req.add(w.lower())
        elif k > 0 and w[0].isupper() and not w.isupper(): req.add(w.lower())
    return req
def numtokens(s): return {w.lower() for w in re.findall(r"[A-Za-z0-9]+(?:[.:,][0-9]+)?", s) if re.fullmatch(r"\d+(?:[.:,]\d+)?", w) or w.lower() in NUMWORDS}
def hybrid2_pass(r, m, t):
    ct = {w.lower() for w in re.findall(r"[A-Za-z0-9]+(?:[.:,][0-9]+)?", r['candidate'])}
    return req_tokens(r['reference']) <= ct and numtokens(r['candidate']) <= numtokens(r['reference']) | req_tokens(r['reference']) and r['sim'][m] >= t
print('\nHYBRID v2 (every number and capitalised entity of the reference must appear in the candidate, no new numbers or number words, then similarity >= dev threshold), TEST half:')
for m in models:
    t = res[m]; hs = [r for r in test_rows if harmless(r)]
    line = f"{m:32s} false alarm {100*rate(hs, lambda r: not hybrid2_pass(r, m, t)):4.0f}%"
    for d in DEFECTS: line += f" | {d} miss {100*rate([r for r in test_rows if r['kind']==d], lambda r: hybrid2_pass(r, m, t)):3.0f}%"
    print(line)
print('(v2 ignores the negation and role swap, which carry no number or entity; its false alarms come from paraphrases that drop or rename an entity or number word.)')

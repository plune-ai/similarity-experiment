"""Adds OpenAI text-embedding-3-small vectors to data/embeddings.json style files. usage: OPENAI_API_KEY=... python3 scripts/embed_openai.py  (the key comes from the environment only)"""
import json, math, os, urllib.request
texts = json.load(open('data/texts.json'))
req = urllib.request.Request('https://api.openai.com/v1/embeddings', json.dumps({"model": "text-embedding-3-small", "input": texts}).encode(), {"Authorization": "Bearer " + os.environ['OPENAI_API_KEY'], "Content-Type": "application/json"})
vecs = [x['embedding'] for x in sorted(json.load(urllib.request.urlopen(req, timeout=120))['data'], key=lambda x: x['index'])]
norm = lambda v: [x / math.sqrt(sum(y * y for y in v)) for x in v]
print(json.dumps([norm(v) for v in vecs])[:80], '... (merge into data/embeddings.json under "openai-text-embedding-3-small")')

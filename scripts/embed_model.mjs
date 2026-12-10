// usage: node embed_model.mjs MODEL POOLING PREFIX < texts.json > vectors.json  (JSON array of strings in, array of normalised vectors out)
import { pipeline } from '@huggingface/transformers';
const [model, pooling, prefix = ''] = process.argv.slice(2);
let raw = ''; for await (const c of process.stdin) raw += c;
const texts = JSON.parse(raw);
const ex = await pipeline('feature-extraction', model);
const out = [];
for (const t of texts) out.push(Array.from((await ex(prefix + t, { pooling, normalize: true })).data));
process.stdout.write(JSON.stringify(out));

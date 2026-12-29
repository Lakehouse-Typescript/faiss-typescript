import { IndexFlat, IndexIVFPQ, IndexHNSWFlat, IndexPQ, deserializeIndex } from 'faiss-typescript'
import { random, vectors } from './data.mjs'
import assert from 'node:assert/strict'
const rng = random(1717),
  next = (n) => Math.floor(rng() * n)
for (let trial = 0; trial < 160; trial++) {
  const m = 1 + next(8),
    d = m * (1 + next(5)),
    bits = 1 + next(6),
    n = 65 + next(110),
    nl = 1 + next(10)
  const metric = ['ip', 'l2', 'cosine'][next(3)],
    q = vectors(3, d, trial + 10000)
  const x = vectors(n, d, trial)
  const ids = Array.from({ length: n }, (_, i) => 2 ** 36 + i * 127)
  const start = 1 + next(n - 1),
    filter = (id) => id % 3 > 0
  const graph = new IndexHNSWFlat(d, 2 + next(7), { metric, efConstruction: 14, seed: trial })
  const opt = { iterations: 4, metric, seed: trial, opq: trial % 7 === 0 ? 2 : false, storeVectors: true }
  const compressed =
    trial % 2 ? new IndexIVFPQ(d, nl, m, bits, { ...opt, nprobe: nl }) : new IndexPQ(d, m, bits, opt)
  compressed.train(x)
  const f = new IndexFlat(d, metric).add(x, ids)
  const truth = f.search(q, n, { filter })
  for (const index of [graph, compressed]) {
    index.add(x.slice(0, d * start), ids.slice(0, start))
    const other = deserializeIndex(index.serialize())
    for (const dst of [index, other]) dst.add(x.slice(d * start), ids.slice(start))
    assert.deepEqual(other.serialize(), index.serialize())
    const result = other.search(q, n, other.kind === 'HNSW' ? { efSearch: n, filter } : { rerank: n, filter })
    assert.deepEqual(result, truth)
  }
  if (metric === 'l2' && compressed.kind === 'IVFPQ' && trial % 3 === 0) compressed.precomputeTables()
  const rebuilt = new IndexFlat(d, metric).add(
    ids.map((id) => compressed.reconstruct(id)),
    ids,
  )
  const lookup = compressed.search(q, n),
    rebuiltResult = rebuilt.search(q, n)
  for (let j = 0; j < lookup.labels.length; j++) {
    const gap = Math.abs(lookup.distances[j] - rebuiltResult.distances[j])
    if (!Number.isFinite(gap) || gap > 0.00002)
      throw new Error(JSON.stringify({ trial, d, m, n, bits, nl, metric, j, gap }))
  }
  if (trial % 40 === 39) console.log('Completed', trial + 1, 'configurations')
}

import assert from 'node:assert/strict'
import test from 'node:test'
import { IndexFlat, IndexHNSWFlat, IndexIVFPQ, IndexPQ, deserializeIndex } from 'faiss-typescript'
import { vectors } from '../scripts/data.mjs'

// Float32 normalization gives slightly different dot products beyond +/-1.
// The two stored rows tie at both ends of the public cosine interval.
const rows = [
  [1, 0.001],
  [1, 0.001001],
]
const queries = [rows[0], [-1, -0.001]]
const cosine = { metric: 'cosine', storeVectors: true }

for (const index of [
  new IndexHNSWFlat(2, 2, { metric: 'cosine', efSearch: 2 }),
  new IndexPQ(2, 1, 1, cosine),
  new IndexIVFPQ(2, 1, 1, 1, cosine),
]) {
  test(`${index.kind} selects the smaller ID before truncating cosine ties`, () => {
    index.train(rows)
    for (const ids of [
      [1, 2],
      [2, 1],
    ]) {
      index.reset()
      // Keep the search narrower than the index, including during reranking.
      index.add([...rows, [0, 1]], [...ids, 3])
      const filter = (id) => id !== 3
      const options = index.kind === 'HNSW' ? [{ efSearch: 1 }] : [{}, { rerank: 1 }, { rerank: 2 }]
      const flat = new IndexFlat(2, 'cosine').add(rows, ids)
      const expected = flat.search(queries, 1)
      assert.deepEqual([...expected.labels], [1, 1])
      assert.deepEqual([...expected.distances], [1, -1])
      for (const search of options) {
        assert.deepEqual(index.search(queries, 1, { filter, ...search }), expected)
      }
      assert.deepEqual(
        deserializeIndex(index.serialize()).search(queries, 2, { filter }),
        flat.search(queries, 2),
      )
    }
  })
}

for (const metric of ['l2', 'ip', 'cosine']) {
  test(`full-width HNSW and exhaustive reranking match flat ${metric} after loading`, () => {
    const n = 48
    const d = 8
    const x = vectors(n, d, 17)
    const ids = Array.from({ length: n }, (_, i) => Number.MAX_SAFE_INTEGER - i)
    const q = vectors(3, d, 71)
    const flat = new IndexFlat(d, metric).add(x, ids)
    const options = { metric, opq: 1, storeVectors: true }
    for (const index of [
      new IndexHNSWFlat(d, 4, { metric, efSearch: 4 }),
      new IndexPQ(d, 2, 2, options),
      new IndexIVFPQ(d, 4, 2, 2, options),
    ]) {
      const restored = deserializeIndex(index.train(x).add(x, ids).serialize())
      for (const k of [3, n + 2]) {
        const out = { labels: new Float64Array(3 * k), distances: new Float64Array(3 * k) }
        const search = {}
        if (index.kind === 'HNSW') {
          search.efSearch = k < n ? n : 4
        } else {
          search.rerank = Math.max(n, k)
        }
        if (index.kind === 'IVFPQ') {
          search.nprobe = 4
          search.maxCodes = n + 1
        }
        assert.deepEqual(restored.searchInto(q, k, out, search), flat.search(q, k))
      }
    }
  })
}

for (const metric of ['ip', 'cosine']) {
  test(`PQ preserves small ${metric} scores when different blocks cancel`, () => {
    // Both rows are unit vectors and decode exactly. The first and last
    // blocks cancel, leaving only the second block to decide the winner.
    const rows = [
      [0.5, -0.5, 0.5, 0, -0.5],
      [0.5, 0.5, 0.5, 0, -0.5],
    ]
    const ids = [7, 91]
    const queries = [
      [2 ** 64, 1, 0, 0, 2 ** 64],
      [0, 0, 0, 0, 0],
      [2 ** 64, -1, 0, 0, 2 ** 64],
    ]
    const flat = new IndexFlat(5, metric).add(rows, ids)
    assert.deepEqual([...flat.search(queries, 1).labels], [91, 7, 7])
    for (const storeVectors of [false, true]) {
      const index = new IndexPQ(5, 5, 1, { metric, storeVectors }).train(rows).add(rows, ids)
      for (const id of ids) {
        assert.deepEqual(index.reconstruct(id), flat.reconstruct(id))
      }
      assert.deepEqual(index.search(queries, 2), flat.search(queries, 2))
      const restored = deserializeIndex(index.serialize())
      assert.deepEqual(
        restored.search(queries, 1, storeVectors ? { rerank: 1 } : {}),
        flat.search(queries, 1),
      )
    }
  })

  test(`IVF-PQ preserves small ${metric} scores before trimming the shortlist`, () => {
    const rows = [
      [0, -1],
      [0, 1],
    ]
    const ids = [7, 91]
    const queries = [
      [2 ** 64, 1],
      [2 ** 64, -1],
      [0, 0],
    ]
    // Both rows decode exactly. The centroid contributes 2**64 before
    // normalization, enough to hide the +/-1 term in the residual score.
    const training = [...rows, [1, 0], [1, 0]]
    const flat = new IndexFlat(2, metric).add(rows, ids)
    for (const storeVectors of [false, true]) {
      const index = new IndexIVFPQ(2, 1, 1, 2, { metric, storeVectors }).train(training).add(rows, ids)
      for (const id of ids) {
        assert.deepEqual(index.reconstruct(id), flat.reconstruct(id))
      }
      assert.deepEqual(index.search(queries, 2), flat.search(queries, 2))
      const restored = deserializeIndex(index.serialize())
      assert.deepEqual(
        restored.search(queries, 1, storeVectors ? { rerank: 1 } : {}),
        flat.search(queries, 1),
      )
    }
  })

  test(`IVF-PQ handles cancellation inside the coarse ${metric} score`, () => {
    const rows = [
      [0, -1, 0, 0, 0],
      [0, 1, 0, 0, 0],
    ]
    const big = 2 ** 64
    const queries = [
      [big, 1, 0, 1, -big],
      [-big, -1, 0, 1, big],
    ]
    const expected = new IndexFlat(5, metric).add(rows).search(queries, 2)
    // The first and last coordinates cancel in the coarse score itself.
    // The residual lookup loses the second coordinate in both cases.
    for (const middle of [0, 1]) {
      const center = [1, 0, 0, middle, 1]
      const training = [...rows, ...Array(6).fill(center)]
      const index = new IndexIVFPQ(5, 1, 5, 3, { metric }).train(training).add(rows)
      assert.deepEqual(index.search(queries, 2), expected)
    }
  })
}

test('PQ and IVF-PQ account for large codebook values even with a small query', () => {
  const big = 2 ** 64
  const rows = [
    [big, -1, 0, 0, -big, 4],
    [big, 1, 0, 0, -big, 4],
    [-big, 1, 0, 0, big, 4],
    [-big, -1, 0, 0, big, 4],
  ]
  const query = [1, 1, 0, 0, 1, 1]
  const flat = new IndexFlat(6, 'ip').add(rows)
  const expected = flat.search(query, 4)
  assert.deepEqual([...expected.distances], [5, 5, 3, 3])
  const options = { metric: 'ip', storeVectors: true }
  // With six blocks the lookup gives 4 for every row. With three blocks
  // the smaller terms also disappear inside the individual dot products.
  for (const index of [
    new IndexPQ(6, 6, 1, options),
    new IndexIVFPQ(6, 1, 6, 1, options),
    new IndexPQ(6, 3, 2, options),
    new IndexIVFPQ(6, 1, 3, 2, options),
  ]) {
    index.train(rows).add(rows)
    assert.deepEqual(index.search(query, 4), expected)
    const restored = deserializeIndex(index.serialize())
    assert.deepEqual(restored.search(query, 1, { rerank: 1 }), flat.search(query, 1))
  }
})

test('reranking respects IVF list order, probe limits and code budgets before filtering', () => {
  const data = [
    [9, 9],
    [10, 10],
    [0, 0],
    [1, 1],
    [3, 3],
    [8, 8],
  ]
  const ids = [90, 100, 0, 10, 30, 80]
  const index = new IndexIVFPQ(2, 2, 1, 1, { storeVectors: true }).train(data).add(data, ids)
  const query = [1, 1]
  const opts = { rerank: 6, nprobe: 2 }
  assert.deepEqual([...index.search(query, 4, { ...opts, nprobe: 1 }).labels], [10, 0, 30, -1])
  assert.deepEqual([...index.search(query, 2, { ...opts, maxCodes: 1 }).labels], [0, -1])
  const seen = []
  const filter = (id) => {
    seen.push(id)
    return id !== 0
  }
  assert.deepEqual([...index.search(query, 3, { ...opts, maxCodes: 2, filter }).labels], [10, -1, -1])
  assert.deepEqual(seen, [0, 10])
  seen.length = 0
  assert.deepEqual([...index.search(query, 3, { ...opts, filter }).labels], [10, 30, 80])
  assert.deepEqual(seen, [0, 10, 30, 90, 100, 80])
  assert.throws(() => index.search(query, 1, { ...opts, maxCodes: 0 }), /maxCodes/)
  assert.throws(() => index.search(query, 1, { ...opts, nprobe: 3 }), /nprobe/)

  // An empty nearest list consumes a probe but no codes.
  index.reset()
  index.add(data.slice(0, 2), ids.slice(0, 2))
  assert.deepEqual([...index.search(query, 2, { ...opts, nprobe: 1 }).labels], [-1, -1])
  assert.deepEqual([...index.search(query, 2, { ...opts, maxCodes: 1 }).labels], [90, -1])
})

test('one IVF batch can switch between a partial shortlist and reranking an entire list', () => {
  // Training at the two centers makes every residual code identical. The
  // larger list drops ID 30 on the compressed tie, even for an exact match.
  const index = new IndexIVFPQ(1, 2, 1, 1, { storeVectors: true })
    .train([0, 0, 100, 100])
    .add([0, 100, 1, 101, 2], [30, 50, 20, 40, 10])
  const queries = [0, 100, 0]
  for (const model of [index, deserializeIndex(index.serialize()).precomputeTables()]) {
    const seen = []
    const filter = (id) => {
      seen.push(id)
      return true
    }
    const result = model.search(queries, 2, { rerank: 2, filter })
    assert.deepEqual([...result.labels], [20, 10, 50, 40, 20, 10])
    assert.deepEqual([...result.distances], [1, 4, 0, 1, 1, 4])
    assert.deepEqual(seen, [30, 20, 10, 50, 40, 30, 20, 10])
    const limited = model.search(queries, 2, { rerank: 2, maxCodes: 2 })
    assert.deepEqual([...limited.labels], [30, 20, 50, 40, 30, 20])
  }
})

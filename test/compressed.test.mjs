import assert from 'node:assert/strict'
import test from 'node:test'
import { IndexFlat, IndexIVFPQ, IndexPQ, deserializeIndex } from 'faiss-typescript'
import { vectors, recall } from '../scripts/data.mjs'

const d = 12,
  n = 300
const training = vectors(560, d, 44),
  x = vectors(n, d, 52),
  q = vectors(9, d, 91)
const ids = Array.from({ length: n }, (_, i) => 10000 - 3 * i)
const filter = (id) => id % 2 === 0

for (const metric of ['l2', 'ip', 'cosine'])
  for (const opq of [false, 2]) {
    test(`ADC matches reconstructed search, ${metric}, OPQ ${!!opq}`, () => {
      const options = { metric, opq, storeVectors: true, iterations: 5 }
      for (const index of [
        new IndexIVFPQ(d, 9, 6, 5, { ...options, nprobe: 9 }),
        new IndexPQ(d, 6, 5, options),
      ]) {
        index
          .train(training)
          .add(x.subarray(0, d * 100), ids.slice(0, 100))
          .addWithIds(x.subarray(d * 100), ids.slice(100))
        const rebuilt = new IndexFlat(d, metric).add(
          ids.map((id) => index.reconstruct(id)),
          ids,
        )
        const expected = rebuilt.search(q, 12, { filter })
        const approx = index.search(q, 12, { filter })
        assert.deepEqual(approx.labels, expected.labels)
        for (let i = 0; i < approx.distances.length; i++) {
          assert.ok(Math.abs(approx.distances[i] - expected.distances[i]) < 1e-5)
        }
        const exact = new IndexFlat(d, metric).add(x, ids).search(q, 12, { filter })
        assert.deepEqual(index.search(q, 12, { filter, rerank: n }), exact)
        const restored = deserializeIndex(index.serialize())
        assert.deepEqual(restored.search(q, 12, { filter }), approx)
        assert.deepEqual(restored.search(q, 12, { filter, rerank: n }), exact)
        assert.deepEqual(restored.serialize(), index.serialize())
      }
    })
  }

test('IVF probes visit the nearest coarse lists, respect budgets and use residual codes', () => {
  const index = new IndexIVFPQ(d, 7, 4, 4, { nprobe: 2 }).train(training).add(x)
  const coarse = new IndexFlat(d).add(index.coarseCentroids)
  const expected = coarse.search(x, 1).labels
  const actual = index.listIds
  assert.deepEqual([...actual], [...expected])
  assert.equal(
    index.listSizes.reduce((a, b) => a + b, 0),
    n,
  )
  const residuals = x.map((v, i) => v - index.coarseCentroids[actual[Math.floor(i / d)] * d + (i % d)])
  assert.deepEqual(index.quantizer.computeCodes(residuals), index.codes)
  const query = q.subarray(0, d)
  const nearest = coarse.search(query, 3).labels
  for (const probes of [1, 2, 3]) {
    const labels = index.search(query, n, { nprobe: probes }).labels.filter((id) => id !== -1)
    const counts = index.listSizes
    assert.equal(
      labels.length,
      nearest.slice(0, probes).reduce((s, c) => s + counts[c], 0),
    )
    assert.ok(labels.every((id) => nearest.slice(0, probes).includes(actual[id])))
    assert.equal(new Set(labels).size, labels.length)
    assert.equal(index.nprobe, 2)
  }
  const limited = index.search(query, 20, { maxCodes: 4 })
  assert.equal(limited.labels.filter((i) => i !== -1).length, 4)
  assert.equal(limited.distances[4], Infinity)
  index.nprobe = 7
  assert.equal(index.search(query, 500).labels.filter((i) => i !== -1).length, n)
  assert.throws(() => {
    index.nprobe = 8
  }, /nprobe/)
  assert.throws(() => index.search(query, 10, { nprobe: 0 }), /nprobe/)
  assert.throws(() => index.search(query, 10, { maxCodes: 0 }), /maxCodes/)
})

test('search can recover exact neighbors by reranking a compressed shortlist', () => {
  const index = new IndexIVFPQ(d, 12, 6, 4, { nprobe: 8, storeVectors: true }).train(training).add(x)
  const queries = vectors(64, d, 9)
  const truth = new IndexFlat(d).add(x).search(queries, 5)
  const approx = index.search(queries, 5)
  const refined = index.search(queries, 5, { rerank: 48 })
  const first = recall(approx.labels, truth.labels, 5),
    second = recall(refined.labels, truth.labels, 5)
  assert.ok(first > 0.45 && second > 0.93 && second > first, `recall ${first} -> ${second}`)
  assert.throws(() => index.search(queries, 6, { rerank: 5 }), /rerank/)
})

test('compressed indexes retain learned parameters through reset and support explicit retraining', () => {
  for (const index of [new IndexPQ(d, 4, 4), new IndexIVFPQ(d, 32, 4, 4)]) {
    assert.equal(index.isTrained, false)
    assert.throws(() => index.search(q, 1), /Train/)
    assert.throws(() => index.add(x), /Train/)
    assert.throws(() => index.train(q), /Training/)
    index.train(training)
    const trained = index.serialize()
    assert.ok(index.search(q, 2).labels.every((i) => i === -1))
    assert.throws(() => index.train([]))
    assert.deepEqual(index.serialize(), trained)
    index.add(x)
    assert.throws(() => index.train(x), /Reset/)
    assert.throws(() => index.search(q, 1, { rerank: 2 }), /storeVectors/)
    const codes = index.codes
    index.codes.fill(0)
    index.quantizer.train(x)
    assert.deepEqual(index.codes, codes)
    index.reset()
    assert.equal(index.ntotal, 0)
    assert.equal(index.isTrained, true)
    assert.deepEqual(index.serialize(), trained)
    index.add(x)
    assert.deepEqual(index.codes, codes)
    index.reset()
    index.train(x)
    assert.notDeepEqual(index.serialize(), trained)
  }
})

test('zero cosine residuals stay finite, empty inverted lists are supported', () => {
  const zeros = new Float32Array(64 * 4)
  const index = new IndexIVFPQ(4, 4, 2, 2, { metric: 'cosine', opq: true }).train(zeros).add(zeros)
  assert.deepEqual([...index.listSizes], [64, 0, 0, 0])
  const result = index.search([0, 0, 0, 0], 4, { nprobe: 4 })
  assert.deepEqual([...result.labels], [0, 1, 2, 3])
  assert.ok(result.distances.every((x) => x === 0))
})

test('storage scales with packed code length and optional full rows', () => {
  const plain = new IndexPQ(d, 3, 5).train(training)
  const start = plain.serialize().length
  plain.add(x)
  assert.equal(plain.serialize().length - start, 2 * n)
  const refined = new IndexPQ(d, 3, 5, { storeVectors: true }).train(training).add(x)
  assert.equal(refined.serialize().length - plain.serialize().length, x.byteLength)
  assert.throws(() => new IndexPQ(d, 3, 4, { storeVectors: 'yes' }))
  assert.throws(() => new IndexIVFPQ(d, 0, 3))
  assert.throws(() => new IndexPQ(d, 3, 4, { opq: -1 }))
})

for (const bits of [1, 2, 3, 4, 5, 6, 7, 8]) {
  test(`asymmetric scan at ${bits} bits matches per-row decoding with an odd M`, () => {
    const d = 14,
      m = 7,
      n = 260
    const index = new IndexPQ(d, m, bits, { iterations: 2 }).train(vectors(280, d, 93)).add(vectors(n, d))
    const query = vectors(3, d, 25)
    const reconstructed = new IndexFlat(d).add(index.quantizer.decode(index.codes))
    const expected = reconstructed.search(query, 30)
    const actual = index.search(query, 30)
    assert.deepEqual(actual.labels, expected.labels)
    for (let i = 0; i < actual.labels.length; i++)
      assert.ok(Math.abs(actual.distances[i] - expected.distances[i]) < 1e-10)
  })
}

test('bounded block encoding agrees with uneven append batches and handles failed residuals atomically', () => {
  const index = new IndexIVFPQ(16, 8, 4, 3, { opq: 1, iterations: 3, nprobe: 3 }).train(vectors(200, 16, 32))
  const split = deserializeIndex(index.serialize())
  const batch = vectors(16800, 16, 432)
  index.add(batch)
  split.add(batch.subarray(0, 16000)).add(batch.subarray(16000))
  assert.deepEqual(index.serialize(), split.serialize())
  const huge = new IndexIVFPQ(1, 1, 1, 1).train([3e38, 3e38]).add([3e38])
  const before = huge.serialize()
  assert.throws(() => huge.add([3e38, -3e38]), /finite/)
  assert.deepEqual(huge.serialize(), before)
  assert.equal(huge.add([3e38]).ntotal, 2)
})

test('IVF-PQ keeps fractional query offsets when a large centroid would round them away', () => {
  const rows = [0, 4, 2 ** 26, 2 ** 26]
  const index = new IndexIVFPQ(1, 1, 1, 2).train(rows).add(rows)
  // The float32 residual of 2.5 from the centroid 2**25 rounds to the midpoint.
  const query = [2.5, 1.5, 5.25]
  const expected = new IndexFlat(1).add(rows).search(query, 2)
  assert.deepEqual(index.search(query, 2), expected)
  assert.deepEqual(index.precomputeTables().search(query, 2), expected)
})

test('IVF-PQ resolves cancellation before truncating a cached shortlist', () => {
  // Two lists, each with a large residual on the first axis. The third
  // axis decides the winner and its three-bit code spans two bytes.
  const rows = Array.from({ length: 32 }, (_, i) => [i & 8 ? 2 ** 64 : 0, i & 16 ? 2 ** 70 : 0, i & 7])
  const ids = rows.map((_, i) => 90 + 10 * i)
  const index = new IndexIVFPQ(3, 2, 3, 3, { storeVectors: true }).train(rows).add(rows, ids)
  const queries = [
    [0, 0, 1],
    [1, 0, 1],
    [2 ** 64, 2 ** 70, 5],
  ]
  const flat = new IndexFlat(3).add(rows, ids)
  const restored = deserializeIndex(index.serialize()).precomputeTables()
  assert.deepEqual(restored.search(queries, 4), flat.search(queries, 4))
  const seen = []
  const filter = (id) => {
    seen.push(id)
    return true
  }
  const result = restored.search(queries[0], 1, { maxCodes: 2, rerank: 1, filter })
  assert.deepEqual(result, flat.search(queries[0], 1))
  assert.deepEqual(seen, [90, 100])
  restored.clearPrecomputedTables()
  assert.deepEqual(restored.search(queries, 4), flat.search(queries, 4))
})

test('IVF-PQ handles query residuals beyond float32 range without overflowing the scores', () => {
  const rows = [3e38, 2e38]
  const ids = [77, 21]
  const queries = [-3e38, -2e38, 2e38]
  const flat = new IndexFlat(1).add(rows, ids)
  const index = new IndexIVFPQ(1, 1, 1, 1, { storeVectors: true }).train(rows).add(rows, ids)
  // Both codes reconstruct their original vectors exactly. The query minus
  // the coarse centroid can exceed float32 even though both inputs fit.
  for (const id of ids) {
    assert.deepEqual(index.reconstruct(id), flat.reconstruct(id))
  }
  for (const model of [index, deserializeIndex(index.serialize()).precomputeTables()]) {
    assert.deepEqual(model.search(queries, 2), flat.search(queries, 2))
    assert.deepEqual(model.search(queries, 1, { rerank: 1 }), flat.search(queries, 1))
    assert.deepEqual(model.search(queries, 1, { rerank: 2, filter: () => true }), flat.search(queries, 1))
    assert.deepEqual(
      model.search(queries, 1, { maxCodes: 1, rerank: 1 }),
      flat.search(queries, 1, { filter: (id) => id === 77 }),
    )
  }
})

test('four-coordinate IVF-PQ blocks handle multiple residuals beyond float32 range', () => {
  const scale = 2 ** 127
  const rows = [
    [scale, 1.5 * scale, 1.5 * scale, 0],
    [-scale, scale, scale, scale],
  ]
  const queries = [[scale, -scale, -scale, 0], [-scale, -scale, 1.5 * scale, scale], rows[1]]
  const index = new IndexIVFPQ(4, 1, 1, 1).train(rows).add(rows)
  assert.deepEqual(index.search(queries, 2), new IndexFlat(4).add(rows).search(queries, 2))
})

test('optional IVF-PQ L2 tables preserve recall and remain local to the trained model', () => {
  for (const opq of [false, 2]) {
    const index = new IndexIVFPQ(d, 9, 4, 4, { opq, nprobe: 5 })
    assert.throws(() => index.precomputeTables(), /Train/)
    index.train(training).add(x)
    const expected = index.search(q, 20)
    const initial = index.serialize()
    index.precomputeTables().precomputeTables()
    assert.equal(index.precomputedTableBytes, 8 * 9 * 4 * 16)
    assert.deepEqual(index.serialize(), initial)
    assert.equal(deserializeIndex(initial).precomputedTableBytes, 0)
    const actual = index.search(q, 20)
    assert.deepEqual(actual.labels, expected.labels)
    assert.ok(actual.distances.every((v, i) => v >= 0 && Math.abs(v - expected.distances[i]) < 2e-6))
    index.clearPrecomputedTables()
    assert.equal(index.precomputedTableBytes, 0)
    index.precomputeTables().reset()
    assert.ok(index.precomputedTableBytes > 0)
    index.train(x)
    assert.equal(index.precomputedTableBytes, 0)
  }
  assert.throws(() => new IndexIVFPQ(d, 4, 4, 2, { metric: 'ip' }).train(x).precomputeTables(), /L2/)
})

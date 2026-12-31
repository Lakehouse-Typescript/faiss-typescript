import assert from 'node:assert/strict'
import test from 'node:test'
import { IndexFlat, IndexFlatL2, IndexFlatIP, IndexFlatCosine, normalizeL2 } from 'faiss-typescript'
import { vectors } from '../scripts/data.mjs'

function reference(a, b, metric) {
  const dot = a.reduce((s, x, i) => s + x * b[i], 0)
  if (metric === 'l2') return a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0)
  if (metric === 'ip') return dot
  const scale = Math.hypot(...a) * Math.hypot(...b)
  return scale ? dot / scale : 0
}

for (const metric of ['l2', 'ip', 'cosine']) {
  test(`exact ${metric} against an independent full sort, including scalar tails`, () => {
    for (const d of [1, 3, 4, 11, 32, 127]) {
      const x = vectors(83, d, 70 + d),
        queries = vectors(9, d, 123 + d)
      const ids = Array.from({ length: 83 }, (_, i) => 10000000000 - 2 * i)
      const index = new IndexFlat(d, metric).add(x, ids)
      const { labels, distances } = index.search(queries, 17)
      for (let i = 0; i < 9; i++) {
        const q = queries.slice(i * d, (i + 1) * d)
        const truth = ids.map((id, j) => ({ id, value: reference(x.slice(j * d, (j + 1) * d), q, metric) }))
        truth.sort((a, b) => (metric === 'l2' ? a.value - b.value : b.value - a.value) || a.id - b.id)
        for (let j = 0; j < 17; j++) {
          const pos = 17 * i + j
          assert.equal(labels[pos], truth[j].id)
          assert.ok(Math.abs(distances[pos] - truth[j].value) < 2e-6)
        }
      }
    }
  })
}

test('custom IDs, stable ties, empty rows and missing neighbors', () => {
  const index = new IndexFlatL2(2)
  assert.equal(index.isTrained, true)
  assert.equal(index.train([[1, 1]]), index)
  assert.deepEqual(index.search([], 2).labels, new Float64Array(0))
  assert.deepEqual(
    [
      ...index.search(
        [
          [1, 2],
          [3, 4],
        ],
        2,
      ).labels,
    ],
    [-1, -1, -1, -1],
  )
  index
    .add([
      [1, 0],
      [-1, 0],
    ])
    .addWithIds(
      [
        [0, 1],
        [0, -1],
      ],
      [4, Number.MAX_SAFE_INTEGER],
    )
  index.add([1, 0])
  assert.equal(index.ntotal, 5)
  assert.deepEqual([...index.search([0, 0], 6).labels], [0, 1, 4, 5, Number.MAX_SAFE_INTEGER, -1])
  assert.deepEqual([...index.search([0, 0], 2, { filter: (id) => id > 1 }).labels], [4, 5])
  assert.deepEqual([...index.search([0, 0], 1, { filter: () => false }).distances], [Infinity])
  assert.throws(() => index.reconstruct(2), /Unknown/)
  index.reset()
  assert.equal(index.ntotal, 0)
  assert.deepEqual([...index.add([1, 1]).search([0, 0], 1).labels], [0])
})

test('range search uses strict thresholds and query offsets', () => {
  const l2 = new IndexFlatL2(2).add(
    [
      [0, 0],
      [1, 0],
      [0, 2],
    ],
    [50, 20, 30],
  )
  const { lims, labels, distances } = l2.rangeSearch(
    [
      [0, 0],
      [1, 1],
      [9, 9],
    ],
    2,
  )
  assert.deepEqual([...lims], [0, 2, 3, 3])
  assert.deepEqual([...labels], [50, 20, 20])
  assert.deepEqual([...distances], [0, 1, 1])
  const ip = new IndexFlatIP(1).add([-4, 1, 3])
  assert.deepEqual([...ip.rangeSearch([1], 1).labels], [2])
  assert.deepEqual([...ip.search([-1], 4).distances], [4, -1, -3, -Infinity])
  assert.throws(() => ip.rangeSearch([0], NaN), /threshold/)
})

test('L2 range pruning preserves exact scores, strict cutoffs and insertion order', () => {
  const ids = [70, 30, 90, Number.MAX_SAFE_INTEGER, 5]
  for (const d of [16, 17, 18, 19, 32, 33, 127, 128, 769]) {
    const rows = vectors(ids.length, d, d)
    const queries = vectors(3, d, 23)
    // Share a long prefix so the final coordinate decides whether the first row matches.
    rows.set(queries.subarray(0, d - 1))
    queries[d - 1] = 0
    rows[d - 1] = 1
    const index = new IndexFlatL2(d).add(rows, ids)
    const full = index.rangeSearch(queries, Infinity)
    for (const threshold of [1, 1 + Number.EPSILON, full.distances[2], d]) {
      const expected = { lims: [0], labels: [], distances: [] }
      for (let q = 0; q < 3; q++) {
        for (let j = full.lims[q]; j < full.lims[q + 1]; j++) {
          if (full.distances[j] < threshold) {
            expected.labels.push(full.labels[j])
            expected.distances.push(full.distances[j])
          }
        }
        expected.lims.push(expected.labels.length)
      }
      const result = index.rangeSearch(queries, threshold)
      assert.deepEqual([...result.lims], expected.lims)
      assert.deepEqual([...result.labels], expected.labels)
      assert.deepEqual([...result.distances], expected.distances)
    }
  }
})

test('impossible ranges still validate queries and return one offset per query plus the end', () => {
  for (const [metric, threshold] of [
    ['l2', -Infinity],
    ['l2', 0],
    ['ip', Infinity],
    ['cosine', 1],
    ['cosine', 2],
  ]) {
    const index = new IndexFlat(2, metric).add([3, 4])
    assert.deepEqual(index.rangeSearch([3, 4, 0, 0], threshold), {
      lims: new Uint32Array(3),
      labels: new Float64Array(0),
      distances: new Float64Array(0),
    })
    assert.throws(() => index.rangeSearch([0], threshold), /dimension/)
    assert.throws(() => index.rangeSearch([0, NaN], threshold), /finite/)
  }
})

test('normalization, zero vectors and detached results', () => {
  const x = new Float32Array([3, 4, 0, 0, -6, -8])
  const index = new IndexFlatCosine(2).add(x)
  const q = new Float64Array([3, 4])
  assert.deepEqual(index.reconstruct(0), normalizeL2(q, 2))
  assert.deepEqual([...index.search(q, 3).labels], [0, 1, 2])
  assert.deepEqual([...index.search([0, 0], 3).labels], [0, 1, 2])
  assert.deepEqual([...x], [3, 4, 0, 0, -6, -8])
  x.fill(0)
  index.reconstruct(0).fill(0)
  assert.ok(index.search(q, 1).distances[0] > 0.99999)
})

test('reusable output views support disjoint slices of one buffer', () => {
  const storage = new Float64Array(12)
  const out = { labels: storage.subarray(0, 6), distances: storage.subarray(6) }
  const index = new IndexFlatIP(2).add([
    [1, 2],
    [2, 1],
  ])
  const q = [[0, 1], new Float32Array([1, 0])]
  assert.equal(index.searchInto(q, 3, out), out)
  assert.deepEqual(out, index.search(q, 3))
  index.searchInto(q, 3, out, { filter: () => false })
  assert.ok(out.labels.every((v) => v === -1))
  assert.ok(out.distances.every((v) => v === -Infinity))
  assert.throws(() => index.searchInto(q, 3, { ...out, labels: out.distances }), /disjoint/)
  assert.throws(() => index.searchInto(q, 1, out), /length/)
  const input = new Float32Array(storage.buffer, 0, 4)
  input.fill(0)
  assert.throws(() => index.searchInto(input, 3, out), /disjoint/)
})

test('invalid additions leave the whole index intact', () => {
  const index = new IndexFlat(2).add([
    [0, 1],
    [1, 0],
  ])
  const original = index.serialize()
  for (const x of [
    [[2, 3], [4]],
    [
      [0, 1],
      [2, NaN],
    ],
    [2, 3, 4],
    [1, Infinity],
    [1, 1e150],
    ['1', 2],
    null,
    [1, [3]],
  ]) {
    assert.throws(() => index.add(x))
    assert.deepEqual(index.serialize(), original)
  }
  for (const ids of [[-1, 2], [3, 1], [2, 2], [4, Number.MAX_SAFE_INTEGER + 1], [3], [1.1, 2]]) {
    assert.throws(() =>
      index.add(
        [
          [1, 2],
          [3, 4],
        ],
        ids,
      ),
    )
    assert.deepEqual(index.serialize(), original)
  }
  for (const k of [-2, 0, NaN, 1.1]) assert.throws(() => index.search([0, 0], k), /k must/)
  assert.throws(() => index.search([0, 0], 1, { filter: true }), /filter/)
  assert.throws(() => index.search([0, 0], 1, { nprobe: 2 }), /IVF/)
  assert.throws(() => index.search([0, 0], 1, { efSearch: 2 }), /HNSW/)
  assert.throws(() => index.search([0, 0], 1, { rerank: 2 }), /PQ/)
  assert.throws(() => index.search([0, 0], 1, { filter: () => index.reset() }), /current search/)
  assert.equal(index.search([0, 1], 1).labels[0], 0)
  assert.throws(() => new IndexFlat(0))
  assert.throws(() => new IndexFlat(3, 'foo'))
})

test('cosine scores stay in the unit interval at range boundaries', () => {
  const idx = new IndexFlatCosine(2).add([
    [3, 4],
    [-3, -4],
  ])
  assert.deepEqual([...idx.search([3, 4], 3).distances], [1, -1, -Infinity])
  assert.equal(idx.rangeSearch([3, 4], 1).labels.length, 0)
})

test('searchInto rejects aliasing even for queries converted before scoring', () => {
  const index = new IndexFlatCosine(2).add([[3, 4]])
  const queries = new Float64Array([3, 4])
  const out = { labels: queries, distances: new Float64Array(2) }
  for (const input of [queries, [queries]]) assert.throws(() => index.searchInto(input, 2, out), /disjoint/)
  assert.deepEqual([...queries], [3, 4])
})

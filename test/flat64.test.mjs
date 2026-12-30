import test from 'node:test'
import assert from 'node:assert/strict'
import { IndexFlat64, IndexFlat, IndexFlatCosine, deserializeIndex } from 'faiss-typescript'

const min = -(1n << 63n),
  max = (1n << 63n) - 1n
const ids = [max, 9007199254740992n, -1n, 9007199254740993n, min, -9007199254740993n, 0n]
const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0)
const byId = ids.toSorted(cmp)

test('signed IDs survive snapshots, adjacent high values, legitimate -1, filters and padding', () => {
  const index = new IndexFlat64(2).add(
    ids.map(() => [2, 3]),
    new BigInt64Array(ids),
  )
  const bytes = index.serialize()
  const wrapped = new Uint8Array(bytes.length + 7)
  wrapped.set(bytes, 3)
  const restored = IndexFlat64.deserialize(wrapped.subarray(3, -4))
  wrapped.fill(0)
  assert.deepEqual(restored.serialize(), bytes)
  for (const reader of [index, restored]) {
    const { labels, distances, valid } = reader.search(
      [
        [2, 3],
        [0, 0],
      ],
      9,
    )
    assert.deepEqual([...labels], [...byId, -1n, -1n, ...byId, -1n, -1n])
    assert.deepEqual([...valid], [1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    assert.deepEqual(
      [...distances],
      [...Array(7).fill(0), Infinity, Infinity, ...Array(7).fill(13), Infinity, Infinity],
    )
    assert.deepEqual([...reader.search([2, 3], 3).labels], byId.slice(0, 3))
    assert.deepEqual(
      [...reader.search([2, 3], 3, { filter: (id) => id < 0n }).labels],
      byId.filter((x) => x < 0n),
    )
    assert.deepEqual(reader.reconstruct(min), Float32Array.of(2, 3))
    assert.throws(() => reader.reconstruct(23n), /Unknown/)
    assert.throws(
      () => reader.search([2, 3], 2, { filter: () => reader.upsert([1, 1], [max]) }),
      /current search/,
    )
    assert.throws(
      () => reader.search([2, 3], 2, { filter: () => reader.search([0, 0], 1) }),
      /current search/,
    )
    assert.throws(() => reader.search([2, 3], 2, { filter: 1 }), /filter/)
    assert.equal(reader.search([], 2).valid.length, 0)
  }
  assert.throws(() => deserializeIndex(bytes))
  assert.throws(() => IndexFlat64.deserialize(new IndexFlat(1).serialize()))
  bytes[bytes.length - 1] ^= 1
  assert.throws(() => IndexFlat64.deserialize(bytes))
})
test('signed upserts preserve old snapshots, own buffers and reject partial mutations', () => {
  const index = new IndexFlat64(2)
  const empty = IndexFlat64.deserialize(index.serialize())
  assert.deepEqual([...empty.search([1, 2], 1).valid], [0])
  const labels = BigInt64Array.of(max, min)
  const x = Float32Array.of(8, 8, 3, 3)
  index.add(x, labels)
  labels.fill(0n)
  x.fill(0)
  const first = index.serialize()
  for (const [vectors, keys] of [
    [
      [1, 2, 3, 4],
      [5n, max + 1n],
    ],
    [[1, 2], [min - 1n]],
    [[2, 3], [1]],
    [[2, 3], []],
    [
      [1, 2, 3, 4],
      [max, max],
    ],
    [
      [1, 2, 3, NaN],
      [max, 3n],
    ],
    [[1], [max]],
  ]) {
    assert.throws(() => index.upsert(vectors, keys))
    assert.deepEqual(index.serialize(), first)
  }
  assert.throws(() => index.add([1, 2, 3, 4], [1n, min]), /Duplicate/)
  assert.deepEqual(index.serialize(), first)
  index
    .upsert(
      [
        [1, 1],
        [9, 9],
      ],
      [max, 4n],
    )
    .upsert([1, 1], [max])
  assert.equal(index.ntotal, 3)
  assert.equal(index.search([1, 1], 1).labels[0], max)
  assert.equal(IndexFlat64.deserialize(first).search([1, 1], 1).labels[0], min)
  assert.equal(IndexFlat64.deserialize(index.serialize()).search([1, 1], 1).labels[0], max)
  assert.deepEqual(index.reconstruct(min), Float32Array.of(3, 3))
})

test('cosine ties use the final bounded score before selecting k', () => {
  const vectors = [
    [1, 0.001],
    [1, 0.001001],
  ]
  const a = new IndexFlatCosine(2).add(vectors, [1, 2])
  const b = new IndexFlat64(2, 'cosine').add(vectors, [min, max])
  assert.equal(a.search(vectors[0], 1).labels[0], 1)
  assert.deepEqual([...a.search(vectors[0], 2).distances], [1, 1])
  assert.equal(b.search(vectors[0], 1).labels[0], min)
  assert.equal(b.search([-1, -0.001], 1).labels[0], min)
  assert.deepEqual([...b.search([0, 0], 2).labels], [min, max])
})

for (const metric of ['l2', 'ip', 'cosine'])
  test('independent full sort and signed ranking for ' + metric, () => {
    let seed = 3
    const next = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) % 65) - 32
    for (const d of [1, 3, 4, 7, 8, 11, 64]) {
      const rows = Array.from({ length: 131 }, (_, i) => ({
        id: i < ids.length ? ids[i] : min + BigInt(i),
        x: Array.from({ length: d }, next),
      }))
      for (let i = 3; i < rows.length; i += 9) rows[i].x = rows[i - 1].x
      const queries = Array.from({ length: 5 }, () => Array.from({ length: d }, next))
      const norm = (x) => Math.sqrt(x.reduce((v, a) => v + a * a, 0)) || 1
      const dist = (x, y) => {
        if (metric === 'l2') return x.reduce((s, v, i) => s + (v - y[i]) ** 2, 0)
        if (metric === 'ip') return x.reduce((s, v, i) => s + v * y[i], 0)
        const xn = norm(x),
          yn = norm(y)
        return Math.max(
          -1,
          Math.min(
            1,
            x.reduce((s, v, i) => s + Math.fround(v / xn) * Math.fround(y[i] / yn), 0),
          ),
        )
      }
      const filter = (id) => id % 3n !== 1n
      const k = 13
      const truth = queries.flatMap((query) =>
        rows
          .filter((r) => filter(r.id))
          .map((r) => ({ id: r.id, score: dist(r.x, query) }))
          .sort((a, b) => (metric === 'l2' ? a.score - b.score : b.score - a.score) || cmp(a.id, b.id))
          .slice(0, k),
      )
      for (const order of [rows, rows.toReversed()]) {
        const index = new IndexFlat64(d, metric)
        for (let i = 0; i < order.length; i += 13) {
          const part = order.slice(i, i + 13)
          index.add(
            part.map((row) => row.x),
            part.map((row) => row.id),
          )
        }
        const saved = IndexFlat64.deserialize(index.serialize())
        const result = saved.search(queries, k, { filter })
        assert.ok(result.valid.every((x) => x === 1))
        assert.deepEqual(
          [...result.labels],
          truth.map((t) => t.id),
        )
        result.distances.forEach((value, i) => assert.ok(Math.abs(value - truth[i].score) < 1e-12))
      }
    }
  })

test('four-lane projections preserve full precision and ties across both label types', () => {
  for (const d of [4, 8, 12, 16, 32, 64, 128]) {
    const rows = Array.from({ length: 109 }, (_, i) =>
      Array.from({ length: d }, (_, j) => Math.sin(i * d + j) * 10 ** ((i + j) % 9)),
    )
    const duplicate = rows[71]
    rows[0] = rows[91] = duplicate
    const labels = rows.map((_, i) => rows.length - i)
    const queries = [duplicate, rows[5], rows[59], rows[0].map(() => 0)]
    const numeric = new IndexFlat(d).add(rows, labels)
    const signed = new IndexFlat64(d).add(
      rows,
      labels.map((label) => min + BigInt(label)),
    )
    for (const k of [1, 3, 11, 113]) {
      for (const index of [numeric, signed]) {
        // A filter takes the general search path with the scalar distance routine.
        assert.deepEqual(index.search(queries, k), index.search(queries, k, { filter: () => true }))
      }
    }
  }
})

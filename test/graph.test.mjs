import assert from 'node:assert/strict'
import test from 'node:test'
import { IndexFlat, IndexHNSWFlat, deserializeIndex } from 'faiss-typescript'
import { vectors, recall } from '../scripts/data.mjs'

for (const metric of ['l2', 'ip', 'cosine']) {
  test(`multi-layer HNSW ${metric} recall, graph invariants and filtered traversal`, () => {
    const n = 720,
      d = 16
    const x = vectors(n, d),
      q = vectors(42, d, 322)
    const ids = Array.from({ length: n }, (_, i) => 5000 + i)
    const graph = new IndexHNSWFlat(d, 8, { metric, seed: 8, efSearch: 48, efConstruction: 48 }).add(x, ids)
    assert.ok(graph.maxLevel >= 2)
    for (const id of ids) {
      for (let level = 0; level <= graph.levelOf(id); level++) {
        const links = graph.neighbors(id, level)
        assert.ok(links.length <= (level ? 8 : 16))
        assert.equal(new Set(links).size, links.length)
        assert.ok(!links.includes(id))
        assert.ok(links.every((neighbor) => graph.levelOf(neighbor) >= level))
        if (!level && id > 5000) assert.ok(links.includes(id - 1))
        if (!level && id < 5000 + n - 1) assert.ok(links.includes(id + 1))
      }
    }
    const flat = new IndexFlat(d, metric).add(x, ids)
    const truth = flat.search(q, 10)
    const quality = recall(graph.search(q, 10).labels, truth.labels, 10)
    assert.ok(quality > 0.93, `recall@10 ${quality}`)
    assert.deepEqual(graph.search(q, 10, { efSearch: n }), truth)
    assert.equal(graph.efSearch, 48)
    const filter = (id) => id % 101 === 0
    assert.deepEqual(graph.search(q, 10, { filter, efSearch: 5 }), flat.search(q, 10, { filter }))
    const seen = new Set()
    const only = graph.search(q.slice(0, d), 5, {
      filter: (id) => {
        seen.add(id)
        return id === ids.at(-1)
      },
    })
    assert.equal(seen.size, n)
    assert.deepEqual([...only.labels], [ids.at(-1), -1, -1, -1, -1])
  })
}

test('the hierarchy is deterministic across append batches, snapshot boundaries and reset', () => {
  const x = vectors(220, 9)
  const options = { seed: 0, efConstruction: 20 }
  const graph = new IndexHNSWFlat(9, 5, options)
  assert.equal(graph.maxLevel, -1)
  assert.deepEqual([...graph.search(x.slice(0, 9), 2).labels], [-1, -1])
  graph.add(x.slice(0, 99 * 9))
  const loaded = deserializeIndex(graph.serialize())
  loaded.add(x.slice(99 * 9))
  for (let i = 99 * 9; i < x.length; i += 9) graph.add(x.slice(i, i + 9))
  const expected = new IndexHNSWFlat(9, 5, options).add(x).serialize()
  assert.deepEqual(loaded.serialize(), expected)
  assert.deepEqual(graph.serialize(), expected)
  graph.reset()
  graph.add(x)
  assert.deepEqual(graph.serialize(), expected)
  const first = graph.reconstruct(0)
  assert.deepEqual(first, x.slice(0, 9))
  first.fill(NaN)
  assert.deepEqual(graph.serialize(), expected)
})

test('low-degree graph retains paths across identical vectors and distant clusters', () => {
  const graph = new IndexHNSWFlat(2, 2, { efConstruction: 4, efSearch: 2 })
  const x = Array.from({ length: 300 }, (_, i) => (i < 120 ? [0, 0] : i < 200 ? [500, 500] : [-200, 400]))
  graph.add(x)
  const ids = graph.search([0, 0], 301).labels
  assert.equal(new Set(ids).size, 301)
  assert.equal(ids[300], -1)
  const a = graph.search([0, 0], 5, { filter: (id) => id > 290, efSearch: 15 })
  assert.deepEqual([...a.labels], [291, 292, 293, 294, 295])
  graph.efSearch = 300
  assert.deepEqual(graph.search([500, 500], 5), new IndexFlat(2).add(x).search([500, 500], 5))
})

test('HNSW validates graph parameters and protects a running search', () => {
  assert.throws(() => new IndexHNSWFlat(4, 1))
  assert.throws(() => new IndexHNSWFlat(4, 8, { efConstruction: 6 }))
  const graph = new IndexHNSWFlat(4, 8).add(vectors(16, 4))
  assert.throws(() => graph.neighbors(0, 100))
  assert.throws(() => graph.search([1, 0, 0, 0], 1, { efSearch: 0 }), /efSearch/)
  const q = [1, 1, 1, 1]
  assert.throws(() => graph.search(q, 1, { filter: () => graph.search(q, 1) }), /current search/)
  assert.throws(() => graph.search(q, 1, { filter: () => graph.add(q) }), /current search/)
  assert.equal(graph.ntotal, 16)
  assert.equal(graph.add(q).search(q, 1).labels[0], 16)
})

import assert from 'node:assert/strict'
import test from 'node:test'
import {
  indexFactory,
  deserializeIndex,
  serializeIndex,
  IndexFlatIP,
  IndexHNSWFlat,
  IndexIVFPQ,
  IndexPQ,
} from 'faiss-typescript'
import { vectors } from '../scripts/data.mjs'

const d = 10,
  data = vectors(160, d),
  query = vectors(12, d, 76)

for (const key of ['Flat', 'PQ5x3', 'IVF8,PQ5x4', 'OPQ5,PQ5x5', 'OPQ5,IVF8,PQ5x3', 'HNSW4,Flat']) {
  test(`snapshot round trip, append and independent storage for ${key}`, () => {
    const index = indexFactory(d, key, 'ip')
    const empty = deserializeIndex(index.serialize())
    assert.equal(empty.isTrained, index.isTrained)
    assert.equal(empty.metric, 'ip')
    assert.equal(empty.d, d)
    empty.train(data)
    const ids = Array.from({ length: 160 }, (_, i) => (i % 2 ? 2 ** 40 + i : 300 - i))
    empty.addWithIds(data, ids)
    const bytes = serializeIndex(empty)
    const backing = Buffer.alloc(bytes.length + 7)
    backing.set(bytes, 3)
    const loaded = deserializeIndex(backing.subarray(3, -4))
    backing.fill(0)
    assert.deepEqual(loaded.serialize(), bytes)
    assert.deepEqual(loaded.search(query, 7), empty.search(query, 7))
    assert.deepEqual(loaded.reconstruct(ids[7]), empty.reconstruct(ids[7]))
    empty.add(query)
    loaded.add(query)
    assert.deepEqual(loaded.serialize(), empty.serialize())
    loaded.reset()
    assert.equal(loaded.ntotal, 0)
    assert.equal(empty.ntotal, 172)
    assert.equal(loaded.isTrained, true)
  })
}

test('snapshot format is little endian, versioned and checksummed', () => {
  const bytes = new IndexFlatIP(2).add([0.75, 0.625]).serialize()
  assert.equal(Buffer.from(bytes.subarray(0, 4)).toString(), 'FTS1')
  const view = new DataView(bytes.buffer)
  assert.equal(view.getFloat32(bytes.length - 8, true), 0.75)
  assert.equal(view.getFloat32(bytes.length - 4, true), 0.625)
  for (let i = 0; i < bytes.length; i++) {
    const corrupt = bytes.slice()
    corrupt[i] ^= 1
    assert.throws(() => deserializeIndex(corrupt), /snapshot/)
    assert.throws(() => deserializeIndex(bytes.subarray(0, i)), /snapshot/)
  }
  assert.throws(() => deserializeIndex(new Uint8Array([...bytes, 0])), /snapshot/)
})

test('index factory supports explicit shapes and rejects partial descriptions', () => {
  assert.ok(indexFactory(8, 'Flat', 'ip') instanceof IndexFlatIP)
  assert.ok(indexFactory(8, 'HNSW16') instanceof IndexHNSWFlat)
  assert.ok(indexFactory(8, 'PQ4') instanceof IndexPQ)
  assert.ok(indexFactory(8, 'OPQ4,IVF12,PQ4x4') instanceof IndexIVFPQ)
  for (const description of [
    '',
    'PQ',
    'PQ4x9',
    'OPQ2,PQ4',
    'HNSW0',
    'OPQ4,Flat',
    'IVF0,PQ4',
    'IVF2,',
    'PQ4,extra',
    'IVF2,PQ0',
  ]) {
    assert.throws(() => indexFactory(8, description))
  }
})

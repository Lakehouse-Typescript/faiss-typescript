import assert from 'node:assert/strict'
import test from 'node:test'
import { IndexFlat64 } from 'faiss-typescript'

const columns = { id: 'id', vector: 'embedding' }
const fixed = { kind: 'fixedSizeList', size: 2, child: { type: 'float32' } }
const low = -(1n << 63n),
  high = (1n << 63n) - 1n

function batch(ids, rows, { type = fixed, offset = 0, childOffset = 0, unaligned = false } = {}) {
  const fields = [
    { name: 'embedding', type },
    { name: 'id', type: 'int64' },
  ]
  const raw = rows.flatMap((r) => r ?? [])
  const offsets = [0]
  for (const row of rows) {
    offsets.push(offsets.at(-1) + (row?.length ?? 0))
  }
  const data = new Float32Array([...Array(childOffset).fill(9), ...raw])
  const bytes = new Uint8Array(data.byteLength + Number(unaligned)).subarray(Number(unaligned))
  bytes.set(new Uint8Array(data.buffer))
  const child = {
    length: raw.length,
    nullCount: raw.filter((v) => v === null).length,
    offset: childOffset,
    buffers: [new Uint8Array(), bytes],
    get: (i) => raw[i],
  }
  const values = {
    length: ids.length,
    nullCount: rows.filter((v) => v === null).length,
    isValid: (i) => rows[i + offset] !== null,
    valueOffset: (i) => offsets[i + offset],
    children: [child],
    get: () => assert.fail('Read the coordinate column directly'),
  }
  return {
    numRows: ids.length,
    schema: { fields },
    getChildAt: (i) => [values, { length: ids.length, get: (r) => ids[r] }][i],
  }
}

test('dense slices use parent and child offsets, keeping signed labels and owning the stored data', () => {
  const input = batch(
    [high, -1n, low],
    [
      [0, 0],
      [3, 4],
      [1, 0],
      [0, 1],
      [9, 8],
    ],
    { offset: 1, childOffset: 2 },
  )
  const child = input.getChildAt(0).children[0]
  child.get = () => assert.fail('Dense Float32 coordinates need no scalar calls')
  const index = new IndexFlat64(2).addArrow(input, columns)
  child.buffers[1].fill(0)
  assert.deepEqual(index.reconstruct(high), Float32Array.of(3, 4))
  const result = index.search([1, 0], 5)
  assert.deepEqual([...result.labels], [-1n, low, high, -1n, -1n])
  assert.deepEqual([...result.valid], [1, 1, 1, 0, 0])
  assert.deepEqual([...result.distances], [0, 2, 20, Infinity, Infinity])
  assert.equal(new IndexFlat64(2).addArrow(batch([], []), columns).ntotal, 0)
})

test('nullable, unaligned and variable-size lists preserve row alignment', () => {
  for (const kind of ['list', 'largeList']) {
    for (const child of ['float16', 'float32', 'float64']) {
      const input = batch([high, 0n, -1n], [[7], [3, 4], null, [4, 3]], {
        offset: 1,
        type: { kind, child: { type: child } },
      })
      const index = new IndexFlat64(2, 'cosine')
      assert.throws(() => index.addArrow(input, columns), /Null embedding/)
      assert.equal(index.ntotal, 0)
      index.addArrow(input, { ...columns, nulls: 'skip' })
      assert.equal(index.ntotal, 2)
      assert.deepEqual([...index.search([4, 3], 2).labels], [-1n, high])
    }
  }
  const unaligned = batch([3n], [[2, 4]], { unaligned: true })
  assert.deepEqual(new IndexFlat64(2).addArrow(unaligned, columns).reconstruct(3n), Float32Array.of(2, 4))
})

test('schema, shape, invalid values and duplicate labels reject the whole write', () => {
  const index = new IndexFlat64(2).add([2, 3], [3n])
  const original = index.serialize()
  const list = { kind: 'list', child: { type: 'float64' } }
  for (const [input, opts, error] of [
    [
      batch(
        [1n, 2n],
        [
          [3, 2],
          [4, null],
        ],
      ),
      columns,
      /coordinate/,
    ],
    [
      batch(
        [1n, 2n],
        [
          [3, 2],
          [4, 1e100],
        ],
        { type: list },
      ),
      columns,
      /finite/,
    ],
    [batch([1n, 2n], [[3, 2], [0]], { type: list }), columns, /dimension/],
    [
      batch(
        [1n, 3n],
        [
          [3, 2],
          [2, 1],
        ],
      ),
      columns,
      /Duplicate/,
    ],
    [
      batch(
        [1n, null],
        [
          [3, 2],
          [2, 1],
        ],
      ),
      columns,
      /int64/,
    ],
    [batch([high + 1n], [[1, 0]]), columns, /int64/],
    [batch([], [], { type: { ...fixed, size: 3 } }), columns, /dimension/],
    [batch([], [], { type: { kind: 'list', child: { type: 'int64' } } }), columns, /floating-point/],
    [batch([], []), { id: 'other', vector: 'embedding' }, /Missing/],
    [batch([], []), { ...columns, nulls: 'zero' }, /null embeddings/],
  ]) {
    assert.throws(() => index.addArrow(input, opts), error)
    assert.deepEqual(index.serialize(), original)
  }
  const invalid = batch([], [])
  invalid.schema.fields[1].type = 'uint64'
  assert.throws(() => index.addArrow(invalid, columns), /int64/)
  invalid.schema.fields.push({ name: 'id', type: 'int64' })
  assert.throws(() => index.addArrow(invalid, columns), /Duplicate/)
})

import { integer } from './math.js'

/** The columns used from an arrow-typescript RecordBatch or Table. */
export interface ArrowBatch {
  readonly numRows: number
  readonly schema: { readonly fields: readonly { readonly name: string; readonly type: unknown }[] }
  getChildAt(index: number): ArrowVector | null
}

export interface ArrowVector {
  readonly length: number
  readonly children: readonly ArrowVector[]
  readonly buffers: readonly Uint8Array[]
  readonly offset: number
  readonly nullCount: number
  get(index: number): unknown
  isValid(index: number): boolean
  valueOffset(index: number): number
}

export interface ArrowColumns {
  /** A signed int64 column. */
  readonly id: string
  /** A list, largeList or fixedSizeList of floating-point values. */
  readonly vector: string
  /** Skip rows with absent embeddings. A present embedding always needs every coordinate. */
  readonly nulls?: 'error' | 'skip'
}

function column(batch: ArrowBatch, name: string) {
  if (typeof name !== 'string' || !name.length) {
    throw new TypeError('Provide an Arrow column name')
  }
  const fields = batch.schema.fields
  const index = fields.findIndex((f) => f.name === name)
  if (index === -1) {
    throw new TypeError('Missing Arrow column: ' + name)
  }
  if (fields.some((f, i) => i !== index && f.name === name)) {
    throw new TypeError('Duplicate Arrow column: ' + name)
  }
  const values = batch.getChildAt(index)
  if (!values || values.length !== batch.numRows) {
    throw new TypeError('Invalid Arrow column: ' + name)
  }
  return { values, type: fields[index].type }
}

function floatingList(type: unknown, d: number) {
  if (
    typeof type !== 'object' ||
    type === null ||
    !('kind' in type) ||
    !['list', 'largeList', 'fixedSizeList'].includes(String(type.kind)) ||
    !('child' in type) ||
    typeof type.child !== 'object' ||
    type.child === null ||
    !('type' in type.child) ||
    !['float16', 'float32', 'float64'].includes(String(type.child.type))
  ) {
    throw new TypeError('Expected an Arrow list of floating-point coordinates')
  }
  if (type.kind === 'fixedSizeList' && (!('size' in type) || type.size !== d)) {
    throw new RangeError('Expected a fixed-size list of dimension ' + d)
  }
  return type.kind === 'fixedSizeList' && type.child.type === 'float32'
}

function label(ids: ArrowVector, row: number) {
  const id = ids.get(row)
  if (typeof id !== 'bigint' || BigInt.asIntN(64, id) !== id) {
    throw new RangeError('Expected a signed int64 ID at row ' + row)
  }
  return id
}

// A dense fixed-size list already has the row-major layout used by the index.
// valueOffset includes the parent slice. Child slices contribute their own offset.
function dense(values: ArrowVector, child: ArrowVector, count: number) {
  if (values.nullCount !== 0 || child.nullCount !== 0) {
    return
  }
  const start = values.valueOffset(0)
  const offset = (child.offset + start) * 4
  const data = child.buffers[1]
  if (
    !data ||
    !Number.isSafeInteger(offset) ||
    start < 0 ||
    start + count > child.length ||
    offset < 0 ||
    offset + count * 4 > data.byteLength ||
    (data.byteOffset + offset) % 4
  ) {
    return
  }
  return new Float32Array(data.buffer, data.byteOffset + offset, count)
}

/** @internal */
export function arrowVectors(batch: ArrowBatch, { id, vector, nulls = 'error' }: ArrowColumns, d: number) {
  if (nulls !== 'skip' && nulls !== 'error') {
    throw new TypeError('Expected skip or error for null embeddings')
  }
  const n = integer(batch.numRows, 'row count', 0)
  const ids = column(batch, id)
  if (ids.type !== 'int64') {
    throw new TypeError('Expected an Arrow int64 ID column')
  }
  const { type, values } = column(batch, vector)
  const flat = floatingList(type, d)
  const count = integer(n * d, 'coordinate count', 0)
  const labels: bigint[] = []
  if (!n) {
    return { labels, vectors: new Float32Array() }
  }
  const child = values.children[0]
  if (!child) {
    throw new TypeError('Expected an Arrow coordinate array')
  }
  const direct = flat && dense(values, child, count)
  if (direct) {
    for (let i = 0; i < n; i++) {
      labels.push(label(ids.values, i))
    }
    return { labels, vectors: direct }
  }
  const vectors = new Float32Array(count)
  let k = 0
  for (let i = 0; i < n; i++) {
    if (!values.isValid(i)) {
      if (nulls === 'skip') {
        continue
      }
      throw new TypeError('Null embedding at row ' + i)
    }
    const start = values.valueOffset(i)
    const end = values.valueOffset(i + 1)
    if (!Number.isSafeInteger(start) || start < 0 || end > child.length || end - start !== d) {
      throw new RangeError(`Expected dimension ${d} at row ${i}`)
    }
    labels.push(label(ids.values, i))
    for (let j = start; j < end; j++) {
      const value = child.get(j)
      if (typeof value !== 'number') {
        throw new TypeError(`Invalid coordinate at row ${i}, column ${j - start}`)
      }
      vectors[k++] = value
    }
  }
  return { labels, vectors: vectors.subarray(0, k) }
}

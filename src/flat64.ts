import { arrowVectors, type ArrowBatch, type ArrowColumns } from './arrow.js'
import { check, Reader, Writer } from './binary.js'
import { scanFlat } from './flat.js'
import { Heap } from './heap.js'
import { grow, integer, matrix, metricType, type Metric, type Vectors } from './math.js'

export interface SearchOptions64 {
  filter?: (id: bigint) => boolean
}

export interface SearchResult64 {
  labels: BigInt64Array
  distances: Float64Array
  /** A one marks a real neighbor. Every signed label, including -1n, is valid. */
  valid: Uint8Array
}

const flat64 = 0x01343649 // I64, version 1, inside the portable FTS envelope
const metrics: Metric[] = ['l2', 'ip', 'cosine']
const identity = (row: number) => row

/** Exact vector search with signed 64-bit external labels. */
export class IndexFlat64 {
  private readonly positions = new Map<bigint, number>()
  private ids: BigInt64Array = new BigInt64Array(0)
  private data: Float32Array = new Float32Array(0)
  private searching = false

  constructor(
    readonly d: number,
    readonly metric: Metric = 'l2',
  ) {
    integer(d, 'd')
    metricType(metric)
  }

  get ntotal(): number {
    return this.positions.size
  }

  /** Add new labels. Duplicate labels reject the entire batch. */
  add(vectors: Vectors, ids: ArrayLike<bigint>): this {
    return this.write(vectors, ids, false)
  }

  /** Add one Arrow batch atomically, preserving the signed IDs of all indexed rows. */
  addArrow(batch: ArrowBatch, columns: ArrowColumns): this {
    const { vectors, labels } = arrowVectors(batch, columns, this.d)
    return this.add(vectors, labels)
  }

  /** Replace existing vectors and append new ones, once per label in this batch. */
  upsert(vectors: Vectors, ids: ArrayLike<bigint>): this {
    return this.write(vectors, ids, true)
  }

  private write(vectors: Vectors, ids: ArrayLike<bigint>, replace: boolean) {
    if (this.searching) throw new Error('Finish the current search before reusing this index')
    const x = matrix(vectors, this.d, this.metric === 'cosine')
    const count = x.length / this.d
    if (ids.length !== count) throw new RangeError('Provide one ID per vector')
    const incoming = new Set<bigint>()
    let total = this.ntotal
    for (let i = 0; i < count; i++) {
      const id = ids[i]
      if (typeof id !== 'bigint' || BigInt.asIntN(64, id) !== id)
        throw new RangeError('Expected a signed int64 ID')
      const exists = this.positions.has(id)
      if ((!replace && exists) || incoming.has(id)) throw new RangeError(`Duplicate vector ID ${id}`)
      if (!exists) total++
      incoming.add(id)
    }
    integer(total, 'ntotal', 0)
    this.ids = grow(this.ids, total)
    this.data = grow(this.data, total * this.d)
    let offset = 0
    for (const id of incoming) {
      let row = this.positions.get(id)
      if (row === undefined) {
        row = this.ntotal
        this.positions.set(id, row)
        this.ids[row] = id
      }
      const start = row * this.d
      for (let j = 0; j < this.d; j++) this.data[start + j] = x[offset++]
    }
    return this
  }

  reconstruct(id: bigint): Float32Array {
    const row = this.positions.get(id)
    if (row === undefined) throw new RangeError(`Unknown vector ID ${id}`)
    return this.data.slice(row * this.d, (row + 1) * this.d)
  }

  search(queries: Vectors, k: number, { filter }: SearchOptions64 = {}): SearchResult64 {
    if (this.searching) throw new Error('Finish the current search before reusing this index')
    if (filter !== undefined && typeof filter !== 'function')
      throw new TypeError('Expected a filter function')
    integer(k, 'k')
    const { data, d, ntotal, metric, ids } = this
    const x = matrix(queries, d, metric === 'cosine')
    const size = integer((x.length / d) * k, 'result length', 0)
    const labels = new BigInt64Array(size).fill(-1n)
    const distances = new Float64Array(size).fill(metric === 'l2' ? Infinity : -Infinity)
    const valid = new Uint8Array(size)
    const out = { labels, distances, valid }
    if (!ntotal || !size) return out
    const heap = new Heap(Math.min(k, ntotal), ids)
    const accepts = filter && ((row: number) => filter(ids[row]))
    this.searching = true
    try {
      for (let i = 0, q = 0; i < x.length; i += d, q += k) {
        scanFlat(x, i, data, d, ntotal, metric, heap, identity, accepts)
        while (heap.size) {
          const at = q + heap.size - 1
          distances[at] = metric === 'l2' ? heap.keys[0] : -heap.keys[0]
          labels[at] = ids[heap.pop()]
          valid[at] = 1
        }
      }
    } finally {
      this.searching = false
    }
    return out
  }

  serialize(): Uint8Array {
    const writer = new Writer()
    writer.u32(flat64, metrics.indexOf(this.metric), this.d, this.ntotal)
    writer.array(this.ids.subarray(0, this.ntotal))
    writer.array(this.data.subarray(0, this.ntotal * this.d))
    return writer.finish()
  }

  static deserialize(bytes: Uint8Array): IndexFlat64 {
    const reader = new Reader(bytes)
    check(reader.u32() === flat64)
    const metric = metrics[reader.u32()]
    check(metric)
    const index = new IndexFlat64(reader.u32(), metric)
    const count = integer(reader.u32(), 'ntotal', 0)
    index.ids = reader.array(BigInt64Array, count)
    index.data = reader.array(Float32Array, count * index.d)
    reader.end()
    for (let row = 0; row < count; row++) index.positions.set(index.ids[row], row)
    check(index.ntotal === count)
    return index
  }
}

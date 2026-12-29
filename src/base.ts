import { check, Reader, Writer } from './binary.js'
import { grow, integer, matrix, metricType, type Ids, type Metric, type Vectors } from './math.js'

export interface SearchOptions {
  /** Keep results whose external ID passes this predicate. */
  filter?: (id: number) => boolean
  /** HNSW beam width for this search. */
  efSearch?: number
  /** Number of IVF lists to probe. */
  nprobe?: number
  /** Upper bound on codes visited per IVF query. */
  maxCodes?: number
  /** Rescore this many PQ candidates with stored full vectors. */
  rerank?: number
}

export interface SearchResult {
  /** Row-major [query, rank]. Missing neighbors have label -1. */
  labels: Float64Array
  /** Squared distances for L2, similarities for inner product and cosine. */
  distances: Float64Array
}

export const kinds = ['Flat', 'PQ', 'IVFPQ', 'HNSW'] as const
const metrics: Metric[] = ['l2', 'ip', 'cosine']
export type IndexKind = (typeof kinds)[number]

export interface Header {
  d: number
  metric: Metric
  kind: IndexKind
  count: number
  ids?: Float64Array
}

export function readHeader(reader: Reader): Header {
  const kind = kinds[reader.u32()]
  const metric = metrics[reader.u32()]
  check(kind && metric)
  const d = integer(reader.u32(), 'd')
  const count = integer(reader.u32(), 'ntotal', 0)
  const header: Header = { kind, metric, d, count }
  if (reader.flag()) header.ids = reader.array(Float64Array, count)
  return header
}

export abstract class Index {
  private count = 0
  private nextId = 0
  private ids: Float64Array = new Float64Array(0)
  private rows: Map<number, number> | undefined
  private searching = false
  protected readonly ip: boolean

  protected constructor(
    readonly d: number,
    readonly metric: Metric,
    readonly kind: IndexKind,
  ) {
    integer(d, 'd')
    this.ip = metricType(metric) !== 'l2'
  }

  get ntotal(): number {
    return this.count
  }
  get isTrained(): boolean {
    return true
  }

  /** Flat and HNSW indexes accept vectors immediately. */
  train(vectors: Vectors): this {
    matrix(vectors, this.d)
    return this
  }

  protected ensureIdle() {
    if (this.searching) throw new Error('Finish the current search before reusing this index')
  }

  protected requireTrained() {
    if (!this.isTrained) throw new Error('Train the index before adding or searching vectors')
  }

  protected label(row: number): number {
    return this.rows ? this.ids[row] : row
  }

  protected row(id: number): number {
    const row = this.rows ? this.rows.get(id) : id
    if (row === undefined || !Number.isSafeInteger(row) || row < 0 || row >= this.count) {
      throw new RangeError(`Unknown vector ID ${id}`)
    }
    return row
  }

  private checkIds(ids: Ids, size: number): Float64Array {
    if (ids.length !== size) throw new RangeError('Provide one ID per vector')
    const batch = new Float64Array(size)
    const seen = new Set<number>()
    for (let i = 0; i < size; i++) {
      const id = integer(ids[i], 'ID', 0, Number.MAX_SAFE_INTEGER)
      if ((this.rows ? this.rows.has(id) : id < this.count) || seen.has(id)) {
        throw new RangeError(`Duplicate vector ID ${id}`)
      }
      batch[i] = id
      seen.add(id)
    }
    return batch
  }

  private appendIds(size: number, ids?: Float64Array) {
    if (ids || this.rows) {
      this.ids = grow(this.ids, this.count + size)
      if (!this.rows) {
        this.rows = new Map()
        for (let i = 0; i < this.count; i++) {
          this.ids[i] = i
          this.rows.set(i, i)
        }
      }
      let next = Math.max(this.count, this.nextId)
      for (let i = 0; i < size; i++) {
        if (!ids) while (this.rows.has(next)) next++
        const id = ids ? ids[i] : next++
        this.ids[this.count + i] = id
        this.rows.set(id, this.count + i)
      }
      this.nextId = next
    }
    this.count += size
  }

  /** @internal */
  restoreIds(header: Header) {
    this.appendIds(header.count, header.ids && this.checkIds(header.ids, header.count))
  }

  add(vectors: Vectors, ids?: Ids): this {
    this.ensureIdle()
    this.requireTrained()
    const x = matrix(vectors, this.d, this.metric === 'cosine')
    const size = x.length / this.d
    integer(this.count + size, 'ntotal', 0)
    const batch = ids === undefined ? undefined : this.checkIds(ids, size)
    if (size) {
      this.addRows(x)
      this.appendIds(size, batch)
    }
    return this
  }

  addWithIds(vectors: Vectors, ids: Ids): this {
    return this.add(vectors, ids)
  }

  search(queries: Vectors, k: number, options: SearchOptions = {}): SearchResult {
    return this.run(queries, k, options)
  }

  /** Reuse caller-owned output buffers of exactly queries * k elements. */
  searchInto(queries: Vectors, k: number, out: SearchResult, options: SearchOptions = {}): SearchResult {
    return this.run(queries, k, options, out)
  }

  private run(queries: Vectors, k: number, options: SearchOptions, out?: SearchResult): SearchResult {
    this.ensureIdle()
    this.requireTrained()
    integer(k, 'k')
    if (options.filter !== undefined && typeof options.filter !== 'function')
      throw new TypeError('Expected a filter function')
    if (options.efSearch !== undefined && this.kind !== 'HNSW') throw new RangeError('efSearch requires HNSW')
    if ((options.nprobe !== undefined || options.maxCodes !== undefined) && this.kind !== 'IVFPQ')
      throw new RangeError('nprobe and maxCodes require IVF')
    if (options.rerank !== undefined && this.kind !== 'PQ' && this.kind !== 'IVFPQ')
      throw new RangeError('rerank requires PQ')
    const x = matrix(queries, this.d, this.metric === 'cosine')
    const size = integer((x.length / this.d) * k, 'result length', 0)
    const result = out ?? { labels: new Float64Array(size), distances: new Float64Array(size) }
    const { labels, distances } = result
    if (out) {
      if (!(
        labels instanceof Float64Array &&
        distances instanceof Float64Array &&
        labels.length === size &&
        distances.length === size
      )) {
        throw new RangeError('Expected one Float64Array of length queries * k for each output')
      }
      const aliases = (v: unknown) => ArrayBuffer.isView(v) && (overlap(v, labels) || overlap(v, distances))
      if (
        overlap(labels, distances) ||
        aliases(queries) ||
        (Array.isArray(queries) && queries.some(aliases))
      ) {
        throw new RangeError('Query and output buffers must be disjoint')
      }
    }
    labels.fill(-1)
    distances.fill(this.ip ? -Infinity : Infinity)
    this.searching = true
    try {
      this.searchRows(x, k, result, options)
      // Float32 normalization can put a dot product a few ULPs outside the unit interval.
      if (this.metric === 'cosine') {
        for (let i = 0; i < size; i++) {
          if (labels[i] !== -1) distances[i] = Math.max(-1, Math.min(1, distances[i]))
        }
      }
    } finally {
      this.searching = false
    }
    return result
  }

  /** Remove stored vectors and retain trained parameters. */
  reset(): void {
    this.ensureIdle()
    this.clearRows()
    this.ids = new Float64Array(0)
    this.rows = undefined
    this.count = 0
    this.nextId = 0
  }

  serialize(): Uint8Array {
    const writer = new Writer()
    writer.u32(
      kinds.indexOf(this.kind),
      metrics.indexOf(this.metric),
      this.d,
      this.count,
      Number(!!this.rows),
    )
    if (this.rows) writer.array(this.ids.subarray(0, this.count))
    this.writeData(writer)
    return writer.finish()
  }

  abstract reconstruct(id: number): Float32Array
  protected abstract addRows(x: Float32Array): void
  protected abstract searchRows(x: Float32Array, k: number, out: SearchResult, options: SearchOptions): void
  protected abstract clearRows(): void
  protected abstract writeData(writer: Writer): void
}

function overlap(a: ArrayBufferView, b: ArrayBufferView) {
  return (
    a.buffer === b.buffer &&
    a.byteOffset < b.byteOffset + b.byteLength &&
    b.byteOffset < a.byteOffset + a.byteLength
  )
}

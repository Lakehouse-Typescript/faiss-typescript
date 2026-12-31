import { Index, type Header, type SearchOptions, type SearchResult } from './base.js'
import { check, type Reader, type Writer } from './binary.js'
import { searchFlat } from './flat.js'
import { Heap } from './heap.js'
import { kmeans, sample, trainingOptions, type TrainingOptions } from './kmeans.js'
import {
  clampCosine,
  cost,
  finite,
  grow,
  integer,
  matrix,
  nearest,
  Random,
  type Metric,
  type Vectors,
} from './math.js'
import { OPQMatrix, rotate } from './opq.js'
import { ProductQuantizer } from './pq.js'

export interface PQOptions extends TrainingOptions {
  metric?: Metric
  /** Enable optimized product quantization, optionally specifying the number of rotation updates. */
  opq?: boolean | number
  /** Retain the original search vectors to enable exact reranking. */
  storeVectors?: boolean
}

export interface IVFPQOptions extends PQOptions {
  nprobe?: number
}

class PostingList {
  rows: Uint32Array = new Uint32Array(0)
  size = 0
  add(row: number) {
    this.rows = grow(this.rows, this.size + 1)
    this.rows[this.size++] = row
  }
}

/** Assign each row to a coarse centroid and subtract it before PQ coding. */
function residuals(x: Float32Array, centers: Float32Array, d: number, ip: boolean) {
  const n = x.length / d
  const assignments = new Uint32Array(n)
  const residual = new Float32Array(x.length)
  for (let i = 0; i < n; i++) {
    const list = nearest(x, i * d, centers, 0, d, centers.length / d, ip)
    assignments[i] = list
    for (let j = 0; j < d; j++) residual[i * d + j] = x[i * d + j] - centers[list * d + j]
  }
  finite(residual)
  return { residual, assignments }
}

// Preserve the codebook's float32 rounding where possible. Subtracting two
// finite float32 values can overflow float32, but the query only needs scores.
function queryResidual(y: Float32Array, q: number, centers: Float32Array, base: number, out: Float64Array) {
  for (let j = 0; j < out.length; j++) {
    const diff = y[q + j] - centers[base + j]
    const rounded = Math.fround(diff)
    out[j] = Number.isFinite(rounded) ? rounded : diff
  }
}

abstract class CompressedIndex extends Index {
  readonly codeSize: number
  readonly opqIterations: number
  readonly storeVectors: boolean
  private readonly options: Required<TrainingOptions>
  private pq: ProductQuantizer
  private rotation: Float64Array = new Float64Array(0)
  private centers: Float32Array = new Float32Array(0)
  private packed: Uint8Array = new Uint8Array(0)
  private originals: Float32Array = new Float32Array(0)
  private scales: Float64Array = new Float64Array(0)
  protected assignments: Uint32Array = new Uint32Array(0)
  protected lists: PostingList[] = []
  protected probes = 1
  protected precomputed: Float64Array | undefined

  protected constructor(
    d: number,
    protected readonly partitions: number,
    readonly M: number,
    readonly nbits: number,
    options: PQOptions,
  ) {
    super(d, options.metric ?? 'l2', partitions ? 'IVFPQ' : 'PQ')
    this.pq = new ProductQuantizer(d, M, nbits, options)
    this.codeSize = this.pq.codeSize
    this.options = trainingOptions(options, Math.max(this.pq.ksub, partitions))
    this.opqIterations =
      options.opq === true
        ? 5
        : options.opq === false || options.opq === undefined
          ? 0
          : integer(options.opq, 'opq')
    if (options.storeVectors !== undefined && typeof options.storeVectors !== 'boolean')
      throw new TypeError('storeVectors must be boolean')
    this.storeVectors = options.storeVectors ?? false
  }

  override get isTrained(): boolean {
    return this.pq.isTrained
  }
  /** Packed codes in insertion order. */
  get codes(): Uint8Array {
    return this.packed.slice(0, this.ntotal * this.codeSize)
  }
  get quantizer(): ProductQuantizer {
    this.requireTrained()
    return ProductQuantizer.fromCentroids(this.d, this.M, this.nbits, this.pq.centroids)
  }
  /** The learned OPQ rotation, or an empty array for plain PQ. */
  get rotationMatrix(): Float64Array {
    return this.rotation.slice()
  }

  override train(vectors: Vectors): this {
    this.ensureIdle()
    if (this.ntotal) throw new Error('Reset the index before retraining')
    const { d, M, nbits, ip, options, partitions, opqIterations } = this
    const x = sample(
      matrix(vectors, d, this.metric === 'cosine'),
      d,
      Math.max(this.pq.ksub, partitions),
      options,
    )
    let centers: Float32Array = new Float32Array(0)
    let data = x
    if (partitions) {
      centers = kmeans(x, d, partitions, options.iterations, new Random(options.seed), ip)
      data = residuals(x, centers, d, ip).residual
    }
    let pq: ProductQuantizer
    let rotation: Float64Array = new Float64Array(0)
    if (opqIterations) {
      const opq = new OPQMatrix(d, M, nbits, { ...options, opqIterations }).train(data)
      pq = opq.quantizer
      rotation = opq.matrix
      if (partitions) centers = rotate(centers, d, rotation)
    } else {
      pq = new ProductQuantizer(d, M, nbits, options)
      pq.fit(data)
    }
    this.pq = pq
    this.precomputed = undefined
    this.rotation = rotation
    this.centers = centers
    this.lists = Array.from({ length: partitions }, () => new PostingList())
    return this
  }

  protected clearRows() {
    this.packed = new Uint8Array(0)
    this.originals = new Float32Array(0)
    this.assignments = new Uint32Array(0)
    this.scales = new Float64Array(0)
    this.lists = this.lists.map(() => new PostingList())
  }

  private project(data: Float32Array) {
    return this.rotation.length ? rotate(data, this.d, this.rotation) : data
  }

  protected addRows(x: Float32Array) {
    const { ntotal, d, ip, partitions, centers, codeSize } = this
    const end = ntotal + x.length / d
    this.packed = grow(this.packed, end * codeSize)
    if (partitions) this.assignments = grow(this.assignments, end)
    // Bound projected and residual scratch buffers to about 1 MiB each.
    // Postings are committed after every block has encoded successfully.
    const block = Math.max(1, Math.floor(262144 / d))
    for (let row = ntotal; row < end; row += block) {
      const offset = (row - ntotal) * d
      const projected = this.project(x.subarray(offset, offset + block * d))
      let part = projected
      if (partitions) {
        const { residual, assignments } = residuals(projected, centers, d, ip)
        this.assignments.set(assignments, row)
        part = residual
      }
      this.packed.set(this.pq.encodeRows(part), row * codeSize)
    }
    if (this.storeVectors) {
      this.originals = grow(this.originals, end * d)
      this.originals.set(x, ntotal * d)
    }
    if (partitions) {
      for (let row = ntotal; row < end; row++) this.lists[this.assignments[row]].add(row)
    }
    if (this.metric === 'cosine')
      this.updateScales(ntotal, this.packed.subarray(ntotal * codeSize, end * codeSize))
  }

  // PQ changes vector lengths. Scale the reconstructed dot products to cosine similarity.
  private updateScales(start: number, codes: Uint8Array) {
    const { d, codeSize, centers } = this
    const size = codes.length / codeSize
    this.scales = grow(this.scales, start + size)
    for (let b = 0; b < size; b += 1024) {
      const decoded = this.pq.decode(codes.subarray(b * codeSize, (b + 1024) * codeSize))
      for (let i = 0; i < decoded.length / d; i++) {
        const row = start + b + i
        const base = centers.length ? this.assignments[row] * d : 0
        let norm = 0
        for (let j = 0; j < d; j++) {
          const v = decoded[i * d + j] + (centers.length ? centers[base + j] : 0)
          norm += v * v
        }
        this.scales[row] = norm ? 1 / Math.sqrt(norm) : 0
      }
    }
  }

  /** Decode the stored approximation, even when reranking is enabled. */
  reconstruct(id: number): Float32Array {
    const row = this.row(id)
    const x = this.pq.decode(this.packed.subarray(row * this.codeSize, (row + 1) * this.codeSize))
    if (this.partitions) {
      const base = this.assignments[row] * this.d
      for (let j = 0; j < this.d; j++) x[j] += this.centers[base + j]
    }
    return this.rotation.length ? rotate(x, this.d, this.rotation, true) : x
  }

  private planSearch(k: number, options: SearchOptions) {
    const { ntotal, partitions } = this
    const { filter, rerank } = options
    if (rerank !== undefined) {
      integer(rerank, 'rerank', k)
      if (!this.storeVectors) {
        throw new Error('Reranking requires storeVectors at construction')
      }
    }
    const nprobe = partitions ? integer(options.nprobe ?? this.probes, 'nprobe', 1, partitions) : 1
    const maxCodes =
      options.maxCodes === undefined ? ntotal : Math.min(ntotal, integer(options.maxCodes, 'maxCodes'))
    // Skip projection and code scoring only when every row will be reranked.
    // A filtered IVF search must still visit IDs in probe order.
    const allRows = !partitions || (nprobe === partitions && maxCodes === ntotal && !filter)
    const useFlat = rerank !== undefined && rerank >= ntotal && allRows
    return { filter, rerank, nprobe, maxCodes, useFlat }
  }

  // Select IVF lists and skip lookup tables if every visited row will be reranked.
  private prepareQuery(
    y: Float32Array,
    q: number,
    coarse: Heap,
    table: Float64Array,
    products: Float64Array | undefined,
    rerank: number | undefined,
    maxCodes: number,
  ): boolean {
    const { d, ip, partitions, centers, pq } = this
    if (partitions) {
      for (let c = 0; c < partitions; c++) {
        coarse.offer(cost(ip, y, q, centers, c * d, d), c)
      }
      coarse.sort()
      if (rerank !== undefined && this.coversProbes(coarse, rerank, maxCodes)) {
        return true
      }
    }
    if (products) {
      pq.table(y, q, products, true)
    } else if (ip || !partitions) {
      pq.table(y, q, table, ip)
    }
    return false
  }

  // Count before filtering so the predicate still runs once per visited ID, in probe order.
  private coversProbes(coarse: Heap, rerank: number, maxCodes: number) {
    if (rerank >= maxCodes) {
      return true
    }
    let rows = 0
    for (let p = 0; p < coarse.limit; p++) {
      rows += this.lists[coarse.ids[p]].size
      if (rows > rerank) {
        return false
      }
    }
    return true
  }

  private offerOriginal(x: Float32Array, q: number, row: number, id: number, result: Heap) {
    const value = cost(this.ip, x, q, this.originals, row * this.d, this.d)
    result.offer(this.metric === 'cosine' ? clampCosine(value) : value, id)
  }

  private scanOriginals(
    x: Float32Array,
    q: number,
    list: PostingList,
    count: number,
    result: Heap,
    filter: SearchOptions['filter'],
  ) {
    for (let i = 0; i < count; i++) {
      const row = list.rows[i]
      const id = this.label(row)
      if (!filter || filter(id)) {
        this.offerOriginal(x, q, row, id, result)
      }
    }
  }

  private scanList(
    list: PostingList | undefined,
    count: number,
    table: Float64Array,
    bias: number,
    heap: Heap,
    filter: SearchOptions['filter'],
  ) {
    const { pq, packed, codeSize, scales, ip } = this
    const cosine = this.metric === 'cosine'
    let bound = heap.bound
    for (let i = 0; i < count; i++) {
      const row = list ? list.rows[i] : i
      if (filter && !filter(this.label(row))) {
        continue
      }
      let value = pq.lookup(table, packed, row * codeSize) + bias
      if (cosine) {
        value = clampCosine(value * scales[row])
      }
      const distance = ip ? -value : Math.max(0, value)
      if (distance <= bound) {
        heap.offer(distance, this.label(row))
        bound = heap.bound
      }
    }
  }

  protected searchRows(x: Float32Array, k: number, out: SearchResult, options: SearchOptions) {
    const { d, ip, partitions, pq, centers } = this
    const { filter, rerank, nprobe, maxCodes, useFlat } = this.planSearch(k, options)
    if (!maxCodes || !x.length) {
      return
    }
    if (useFlat) {
      return searchFlat(this, this.originals, x, k, out, (row) => this.label(row), filter)
    }
    const y = this.project(x)
    const result = new Heap(Math.min(maxCodes, k))
    let shortlist: Heap | undefined
    const coarse = new Heap(nprobe)
    const table = new Float64Array(pq.M * pq.ksub)
    const cache = this.precomputed
    const products = cache ? new Float64Array(table.length) : undefined
    const residual = partitions && !ip && !cache ? new Float64Array(d) : undefined
    for (let q = 0, o = 0; q < y.length; q += d, o += k) {
      const direct = this.prepareQuery(y, q, coarse, table, products, rerank, maxCodes)
      let heap = result
      if (!direct && rerank !== undefined) {
        shortlist ??= new Heap(rerank)
        heap = shortlist
      }
      let remaining = maxCodes
      for (let p = 0; p < nprobe && remaining > 0; p++) {
        const c = coarse.ids[p]
        const list = this.lists[c]
        const count = list ? Math.min(remaining, list.size) : remaining
        if (!count) {
          continue
        }
        remaining -= count
        if (direct) {
          this.scanOriginals(x, q, list, count, result, filter)
          continue
        }
        let bias = ip && partitions ? -coarse.keys[p] : 0
        if (cache && products) {
          // ||q - c - r||² = ||q - c||² + (||r||² + 2 c·r) - 2 q·r
          bias = coarse.keys[p]
          const start = c * table.length
          for (let j = 0; j < table.length; j++) {
            table[j] = cache[start + j] - 2 * products[j]
          }
        } else if (residual) {
          queryResidual(y, q, centers, c * d, residual)
          pq.table(residual, 0, table, false)
        }
        this.scanList(list, count, table, bias, heap, filter)
      }
      if (heap !== result) {
        for (let i = 0; i < heap.size; i++) {
          const id = heap.ids[i]
          this.offerOriginal(x, q, this.row(id), id, result)
        }
        heap.size = 0
      }
      result.write(out.labels, out.distances, o, ip)
    }
  }

  protected writeData(writer: Writer) {
    const { ntotal, d, options } = this
    writer.u32(
      this.partitions,
      this.probes,
      this.M,
      this.nbits,
      this.opqIterations,
      Number(this.storeVectors),
      options.seed,
      options.iterations,
      options.maxTrainingPoints,
      Number(this.isTrained),
    )
    if (this.isTrained) {
      writer.array(this.pq.centroids)
      writer.array(this.rotation)
      writer.array(this.centers)
      writer.array(this.packed.subarray(0, ntotal * this.codeSize))
      writer.array(this.assignments.subarray(0, ntotal))
      writer.array(this.originals.subarray(0, ntotal * d))
    }
  }

  private rebuildLists(assignments: Uint32Array) {
    this.assignments = assignments
    this.lists = Array.from({ length: this.partitions }, () => new PostingList())
    for (let i = 0; i < assignments.length; i++) {
      const list = assignments[i]
      check(list < this.partitions)
      this.lists[list].add(i)
    }
  }

  /** @internal */
  static read(reader: Reader, { d, kind, metric, count }: Header): IndexPQ | IndexIVFPQ {
    const partitions = reader.u32(),
      probes = reader.u32(),
      M = reader.u32(),
      nbits = reader.u32()
    check(kind === 'PQ' ? partitions === 0 && probes === 1 : partitions > 0)
    const options = {
      metric,
      opq: reader.u32() || false,
      storeVectors: reader.flag(),
      seed: reader.u32(),
      iterations: reader.u32(),
      maxTrainingPoints: reader.u32(),
    }
    const created = partitions
      ? new IndexIVFPQ(d, partitions, M, nbits, { ...options, nprobe: probes })
      : new IndexPQ(d, M, nbits, options)
    const index: CompressedIndex = created
    if (!reader.flag()) {
      check(!count)
      return created
    }
    index.pq = ProductQuantizer.fromCentroids(d, M, nbits, reader.array(Float32Array, d * (1 << nbits)))
    if (options.opq) index.rotation = reader.array(Float64Array, d * d)
    index.centers = reader.array(Float32Array, partitions * d)
    index.packed = reader.array(Uint8Array, count * index.codeSize)
    if (partitions) index.rebuildLists(reader.array(Uint32Array, count))
    if (options.storeVectors) index.originals = reader.array(Float32Array, count * d)
    if (metric === 'cosine') index.updateScales(0, index.packed)
    return created
  }

  protected get centerCopy() {
    return this.centers.slice()
  }
}

export class IndexPQ extends CompressedIndex {
  constructor(d: number, M: number, nbits = 8, options: PQOptions = {}) {
    super(d, 0, M, nbits, options)
  }
}

export class IndexIVFPQ extends CompressedIndex {
  constructor(
    d: number,
    readonly nlist: number,
    M: number,
    nbits = 8,
    options: IVFPQOptions = {},
  ) {
    super(d, integer(nlist, 'nlist'), M, nbits, options)
    this.nprobe = options.nprobe ?? 1
  }

  /** Cache the list-dependent terms for L2 searches. Rebuild after loading a snapshot. */
  precomputeTables(): this {
    this.ensureIdle()
    this.requireTrained()
    if (this.ip) throw new Error('Precomputed tables are available for squared L2')
    if (this.precomputed) return this
    const pq = this.quantizer
    const norms = pq.computeDistanceTable(new Float32Array(this.d))
    const cache = pq.computeInnerProductTable(this.coarseCentroids)
    for (let i = 0; i < cache.length; i++) cache[i] = norms[i % norms.length] + 2 * cache[i]
    this.precomputed = cache
    return this
  }

  get precomputedTableBytes(): number {
    return this.precomputed?.byteLength ?? 0
  }

  clearPrecomputedTables(): void {
    this.ensureIdle()
    this.precomputed = undefined
  }

  get nprobe(): number {
    return this.probes
  }
  set nprobe(value: number) {
    this.probes = integer(value, 'nprobe', 1, this.nlist)
  }
  get listSizes(): Uint32Array {
    return Uint32Array.from(this.lists, (list) => list.size)
  }
  /** Centroids in the coordinate system used for compressed search. */
  get coarseCentroids(): Float32Array {
    return this.centerCopy
  }
  get listIds(): Uint32Array {
    return this.assignments.slice(0, this.ntotal)
  }
}

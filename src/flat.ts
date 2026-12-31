import { Index, type Header, type SearchOptions, type SearchResult } from './base.js'
import type { Reader, Writer } from './binary.js'
import { Heap } from './heap.js'
import { clampCosine, cost, grow, matrix, type Metric, type Vectors } from './math.js'

/** @internal */
export function scanFlat(
  x: Float32Array,
  offset: number,
  data: Float32Array,
  d: number,
  count: number,
  metric: Metric,
  heap: Heap,
  label: (row: number) => number,
  filter?: (id: number) => boolean,
) {
  let bound = Infinity
  const ip = metric !== 'l2',
    cosine = metric === 'cosine'
  // Reuse the first four query coordinates across all rows. Keep the same
  // four accumulators and pairwise reduction as l2() for exact ties.
  if (!ip && !filter && d % 4 === 0) {
    const a = x[offset],
      b = x[offset + 1],
      c = x[offset + 2],
      e = x[offset + 3]
    for (let row = 0, j = 0; row < count; row++, j += d) {
      let u = (a - data[j]) ** 2,
        v = (b - data[j + 1]) ** 2,
        w = (c - data[j + 2]) ** 2,
        z = (e - data[j + 3]) ** 2
      // Each remaining block adds nonnegative squared differences.
      if (d > 8 && u + v + (w + z) > bound) continue
      for (let p = 4; p < d; p += 4) {
        u += (x[offset + p] - data[j + p]) ** 2
        v += (x[offset + p + 1] - data[j + p + 1]) ** 2
        w += (x[offset + p + 2] - data[j + p + 2]) ** 2
        z += (x[offset + p + 3] - data[j + p + 3]) ** 2
      }
      const score = u + v + (w + z)
      if (score <= bound) {
        heap.offer(score, label(row))
        bound = heap.bound
      }
    }
    return
  }
  for (let row = 0; row < count; row++) {
    if (filter && !filter(label(row))) continue
    const raw = cost(ip, x, offset, data, row * d, d)
    if (raw <= bound) {
      // A dot product can round past either endpoint. Rank the public
      // score and keep testing every tie while the worst cosine is -1.
      heap.offer(cosine ? clampCosine(raw) : raw, label(row))
      bound = cosine && heap.bound === 1 ? Infinity : heap.bound
    }
  }
}

/** @internal Score a batch against the original rows, using the index's external IDs. */
export function searchFlat(
  index: Index,
  data: Float32Array,
  x: Float32Array,
  k: number,
  out: SearchResult,
  label: (row: number) => number,
  filter?: SearchOptions['filter'],
) {
  const { d, metric, ntotal } = index
  if (!ntotal || !x.length) {
    return
  }
  const heap = new Heap(Math.min(k, ntotal))
  for (let i = 0, q = 0; i < x.length; i += d, q += k) {
    scanFlat(x, i, data, d, ntotal, metric, heap, label, filter)
    heap.write(out.labels, out.distances, q, metric !== 'l2')
  }
}

export interface RangeSearchResult extends SearchResult {
  /** The matches for query i occupy [lims[i], lims[i+1]). */
  lims: Uint32Array
}

const rangeBlockSize = 16

// Keep the same four accumulators and reduction order as l2(). Every remaining
// squared difference is nonnegative, so a partial sum can rule out a strict match.
function rangeL2(x: Float32Array, i: number, data: Float32Array, j: number, d: number, bound: number) {
  const end = i + d
  let s0 = 0,
    s1 = 0,
    s2 = 0,
    s3 = 0
  while (i + 3 < end) {
    const stop = Math.min(end, i + rangeBlockSize)
    for (; i + 3 < stop; i += 4, j += 4) {
      s0 += (x[i] - data[j]) ** 2
      s1 += (x[i + 1] - data[j + 1]) ** 2
      s2 += (x[i + 2] - data[j + 2]) ** 2
      s3 += (x[i + 3] - data[j + 3]) ** 2
    }
    if (s0 + s1 + (s2 + s3) >= bound) {
      return bound
    }
  }
  for (; i < end; i++, j++) {
    s0 += (x[i] - data[j]) ** 2
  }
  return s0 + s1 + (s2 + s3)
}

export class IndexFlat extends Index {
  private data: Float32Array = new Float32Array(0)

  constructor(d: number, metric: Metric = 'l2') {
    super(d, metric, 'Flat')
  }

  protected addRows(x: Float32Array) {
    const offset = this.ntotal * this.d
    this.data = grow(this.data, offset + x.length)
    this.data.set(x, offset)
  }

  protected clearRows() {
    this.data = new Float32Array(0)
  }

  reconstruct(id: number): Float32Array {
    const i = this.row(id) * this.d
    return this.data.slice(i, i + this.d)
  }

  protected searchRows(x: Float32Array, k: number, out: SearchResult, { filter }: SearchOptions) {
    searchFlat(this, this.data, x, k, out, (row) => this.label(row), filter)
  }

  /** Strictly below the L2 threshold or above the similarity threshold, in insertion order. */
  rangeSearch(queries: Vectors, threshold: number): RangeSearchResult {
    if (typeof threshold !== 'number' || Number.isNaN(threshold))
      throw new RangeError('Expected a numeric threshold')
    const { d, data, ntotal, ip, metric } = this
    const cosine = metric === 'cosine'
    const x = matrix(queries, d, cosine)
    const lims = new Uint32Array(x.length / d + 1)
    if ((!ip && threshold <= 0) || (cosine && threshold >= 1) || (ip && threshold === Infinity)) {
      return { lims, labels: new Float64Array(0), distances: new Float64Array(0) }
    }
    const bound = ip ? -threshold : threshold
    const prune = !ip && d > rangeBlockSize && threshold < Infinity
    const labels: number[] = [],
      distances: number[] = []
    for (let i = 0, q = 1; i < x.length; i += d, q++) {
      for (let j = 0; j < ntotal; j++) {
        const raw = prune ? rangeL2(x, i, data, j * d, d, bound) : cost(ip, x, i, data, j * d, d)
        const score = cosine ? clampCosine(raw) : raw
        if (score < bound) {
          labels.push(this.label(j))
          distances.push(ip ? -score : score)
        }
      }
      lims[q] = labels.length
    }
    return { lims, labels: new Float64Array(labels), distances: new Float64Array(distances) }
  }

  protected writeData(writer: Writer) {
    writer.array(this.data.subarray(0, this.ntotal * this.d))
  }

  /** @internal */
  static read(reader: Reader, { d, metric, count }: Header): IndexFlat {
    const index =
      metric === 'l2' ? new IndexFlatL2(d) : metric === 'ip' ? new IndexFlatIP(d) : new IndexFlatCosine(d)
    index.data = reader.array(Float32Array, d * count)
    return index
  }
}

export class IndexFlatL2 extends IndexFlat {
  constructor(d: number) {
    super(d, 'l2')
  }
}
export class IndexFlatIP extends IndexFlat {
  constructor(d: number) {
    super(d, 'ip')
  }
}
export class IndexFlatCosine extends IndexFlat {
  constructor(d: number) {
    super(d, 'cosine')
  }
}

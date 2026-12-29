import { Index, type Header, type SearchOptions, type SearchResult } from './base.js'
import type { Reader, Writer } from './binary.js'
import { Heap } from './heap.js'
import { cost, grow, matrix, type Metric, type Vectors } from './math.js'

export interface RangeSearchResult extends SearchResult {
  /** The matches for query i occupy [lims[i], lims[i+1]). */
  lims: Uint32Array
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
    const { d, data, ntotal, ip } = this
    if (!ntotal || !x.length) return
    const heap = new Heap(Math.min(k, ntotal))
    for (let i = 0, q = 0; i < x.length; i += d, q += k) {
      let bound = Infinity
      for (let j = 0; j < ntotal; j++) {
        if (filter && !filter(this.label(j))) continue
        const score = cost(ip, x, i, data, j * d, d)
        if (score <= bound) {
          heap.offer(score, this.label(j))
          bound = heap.bound
        }
      }
      heap.write(out.labels, out.distances, q, ip)
    }
  }

  /** Strictly below the L2 threshold or above the similarity threshold, in insertion order. */
  rangeSearch(queries: Vectors, threshold: number): RangeSearchResult {
    if (typeof threshold !== 'number' || Number.isNaN(threshold))
      throw new RangeError('Expected a numeric threshold')
    const { d, data, ntotal, ip } = this
    const x = matrix(queries, d, this.metric === 'cosine')
    const lims = new Uint32Array(x.length / d + 1)
    const bound = ip ? -threshold : threshold
    const labels: number[] = [],
      distances: number[] = []
    for (let i = 0, q = 1; i < x.length; i += d, q++) {
      for (let j = 0; j < ntotal; j++) {
        const raw = cost(ip, x, i, data, j * d, d)
        const score = this.metric === 'cosine' ? Math.max(-1, Math.min(1, raw)) : raw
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

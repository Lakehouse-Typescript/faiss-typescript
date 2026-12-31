import { type TrainingOptions, kmeans, sample, trainingOptions } from './kmeans.js'
import { dot, finite, integer, l2, matrix, nearest, Random, type Vectors } from './math.js'

/** Independent L2 codebooks, with the first subquantizer in the least significant bits. */
export class ProductQuantizer {
  readonly dsub: number
  readonly ksub: number
  readonly codeSize: number
  private books: Float32Array = new Float32Array(0)
  private maxima: Float32Array | undefined
  private readonly options: Required<TrainingOptions>

  constructor(
    readonly d: number,
    readonly M: number,
    readonly nbits = 8,
    options: TrainingOptions = {},
  ) {
    integer(d, 'd')
    integer(M, 'M', 1, d)
    if (d % M) throw new RangeError('d must be divisible by M')
    this.dsub = d / M
    this.ksub = 1 << integer(nbits, 'nbits', 1, 8)
    this.codeSize = Math.ceil((M * nbits) / 8)
    this.options = trainingOptions(options, this.ksub)
  }

  get isTrained(): boolean {
    return this.books.length !== 0
  }

  /** A copy in [subquantizer, centroid, component] order. */
  get centroids(): Float32Array {
    return this.books.slice()
  }

  static fromCentroids(d: number, M: number, nbits: number, centroids: Float32Array): ProductQuantizer {
    const pq = new ProductQuantizer(d, M, nbits)
    if (!(centroids instanceof Float32Array) || centroids.length !== d * pq.ksub) {
      throw new RangeError('Expected d * 2^nbits centroid components')
    }
    finite(centroids)
    pq.books = centroids.slice()
    return pq
  }

  train(vectors: Vectors): this {
    this.fit(sample(matrix(vectors, this.d), this.d, this.ksub, this.options))
    return this
  }

  /** @internal */
  fit(x: Float32Array, initial?: Float32Array) {
    const { d, dsub, M, ksub, options } = this
    const rng = new Random(options.seed)
    const books = new Float32Array(ksub * d)
    const part = new Float32Array(x.length / M)
    for (let m = 0; m < M; m++) {
      for (let i = 0, j = 0; i < x.length; i += d) {
        const start = i + m * dsub
        for (let h = 0; h < dsub; h++) part[j++] = x[start + h]
      }
      const base = m * ksub * dsub
      books.set(
        kmeans(part, dsub, ksub, options.iterations, rng, false, initial?.subarray(base, base + ksub * dsub)),
        base,
      )
    }
    this.books = books
    this.maxima = undefined
  }

  private ready() {
    if (!this.isTrained) throw new Error('Train the product quantizer first')
  }

  computeCodes(vectors: Vectors): Uint8Array {
    this.ready()
    return this.encodeRows(matrix(vectors, this.d))
  }

  /** @internal */
  encodeRows(x: Float32Array): Uint8Array {
    const { M, d, ksub, dsub, nbits, codeSize, books } = this
    const result = new Uint8Array((x.length / d) * codeSize)
    for (let i = 0, o = 0; i < x.length; i += d, o += codeSize) {
      for (let m = 0; m < M; m++) {
        const c = nearest(x, i + m * dsub, books, m * ksub * dsub, dsub, ksub)
        const bit = m * nbits,
          shift = bit & 7,
          pos = o + (bit >>> 3)
        result[pos] |= c << shift
        if (shift + nbits > 8) result[pos + 1] |= c >>> (8 - shift)
      }
    }
    return result
  }

  private code(codes: Uint8Array, start: number, m: number): number {
    const bit = m * this.nbits,
      pos = start + (bit >>> 3),
      shift = bit & 7
    let c = codes[pos] >>> shift
    if (shift + this.nbits > 8) c |= codes[pos + 1] << (8 - shift)
    return c & (this.ksub - 1)
  }

  decode(codes: Uint8Array): Float32Array {
    this.ready()
    if (!(codes instanceof Uint8Array) || codes.length % this.codeSize)
      throw new RangeError('Expected complete PQ codes')
    const { d, codeSize, M, dsub, ksub, books } = this
    const x = new Float32Array((codes.length / codeSize) * d)
    for (let i = 0, j = 0; i < codes.length; i += codeSize) {
      for (let m = 0; m < M; m++) {
        const off = (m * ksub + this.code(codes, i, m)) * dsub
        for (let h = 0; h < dsub; h++) x[j++] = books[off + h]
      }
    }
    return x
  }

  /** Squared distances in [query, subquantizer, centroid] order. */
  computeDistanceTable(queries: Vectors): Float64Array {
    return this.tables(queries, false)
  }

  computeInnerProductTable(queries: Vectors): Float64Array {
    return this.tables(queries, true)
  }

  private tables(queries: Vectors, ip: boolean): Float64Array {
    this.ready()
    const x = matrix(queries, this.d)
    const width = this.M * this.ksub
    const result = new Float64Array(width * (x.length / this.d))
    for (let i = 0, o = 0; i < x.length; i += this.d, o += width)
      this.table(x, i, result.subarray(o, o + width), ip)
    return result
  }

  /** @internal */
  table(x: Float32Array | Float64Array, i: number, out: Float64Array, ip: boolean) {
    const { M, dsub, ksub, books } = this
    // Load each four-coordinate query block once for the whole codebook.
    // Keep double-precision IVF residuals and the pairwise sums in l2() and dot().
    if (dsub === 4) {
      for (let m = 0, j = 0; m < M; m++, i += 4) {
        const a = x[i],
          b = x[i + 1],
          c = x[i + 2],
          e = x[i + 3]
        if (ip) {
          for (let k = 0; k < ksub; k++, j++) {
            const p = 4 * j
            // The initial +0 also matches dot() when all products are negative zero.
            out[j] = 0 + a * books[p] + b * books[p + 1] + (c * books[p + 2] + e * books[p + 3])
          }
          continue
        }
        for (let k = 0; k < ksub; k++, j++) {
          const u = a - books[4 * j],
            v = b - books[4 * j + 1],
            w = c - books[4 * j + 2],
            z = e - books[4 * j + 3]
          out[j] = u * u + v * v + (w * w + z * z)
        }
      }
      return
    }
    for (let m = 0, j = 0; m < M; m++, i += dsub) {
      for (let c = 0; c < ksub; c++, j++) {
        out[j] = ip ? dot(x, i, books, j * dsub, dsub) : l2(x, i, books, j * dsub, dsub)
      }
    }
  }

  /** @internal Bound the sum of absolute products for any code, including cancellation within blocks. */
  productBound(query: Float32Array, offset: number) {
    const { d, dsub, ksub, books } = this
    if (!this.maxima) {
      const maxima = new Float32Array(d)
      for (let i = 0; i < d; i += dsub) {
        for (let k = 0; k < ksub; k++) {
          const base = i * ksub + k * dsub
          for (let j = 0; j < dsub; j++) {
            maxima[i + j] = Math.max(maxima[i + j], Math.abs(books[base + j]))
          }
        }
      }
      this.maxima = maxima
    }
    let bound = 0
    for (let i = 0; i < d; i++) {
      bound += Math.abs(query[offset + i]) * this.maxima[i]
    }
    return bound
  }

  /** @internal Score a cancellation-prone row directly from its packed code. */
  decodedScore(table: PQTable, codes: Uint8Array, start: number) {
    const { query, centers, offset, center, ip, scratch } = table
    const { M, d, dsub, ksub, books } = this
    let sum = 0
    for (let m = 0, j = 0; m < M; m++) {
      const book = (m * ksub + this.code(codes, start, m)) * dsub
      for (let h = 0; h < dsub; h++, j++) {
        const component = books[book + h] + (centers.length ? centers[center + j] : 0)
        if (ip) {
          scratch[j] = component
        } else {
          const delta = query[offset + j] - component
          sum += delta * delta
        }
      }
    }
    // Match the reduction order of flat inner product search.
    return ip ? dot(scratch, 0, query, offset, d) : sum
  }

  /** @internal */
  lookup(table: Float64Array, codes: Uint8Array, start: number): number {
    let sum = 0
    if (this.nbits === 8) {
      for (let m = 0; m < this.M; m++) {
        sum += table[m * 256 + codes[start + m]]
      }
    } else if (this.nbits === 6) {
      return this.lookup6(table, codes, start)
    } else if (this.nbits === 4) {
      // Each byte holds two subcodes, except for the low nibble of an odd tail.
      let m = 0
      for (let j = start; m + 1 < this.M; m += 2, j++) {
        const byte = codes[j]
        sum += table[m * 16 + (byte & 15)]
        sum += table[(m + 1) * 16 + (byte >>> 4)]
      }
      if (m < this.M) {
        sum += table[m * 16 + (codes[start + (m >>> 1)] & 15)]
      }
    } else {
      for (let m = 0; m < this.M; m++) {
        sum += table[m * this.ksub + this.code(codes, start, m)]
      }
    }
    return sum
  }

  private lookup6(table: Float64Array, codes: Uint8Array, start: number): number {
    let sum = 0
    // Four adjacent codes occupy exactly three bytes.
    let m = 0
    for (let j = start; m + 3 < this.M; m += 4, j += 3) {
      const a = codes[j],
        b = codes[j + 1],
        c = codes[j + 2]
      sum += table[m * 64 + (a & 63)]
      sum += table[m * 64 + 64 + ((a >>> 6) | ((b & 15) << 2))]
      sum += table[m * 64 + 128 + ((b >>> 4) | ((c & 3) << 4))]
      sum += table[m * 64 + 192 + (c >>> 2)]
    }
    for (; m < this.M; m++) {
      sum += table[m * 64 + this.code(codes, start, m)]
    }
    return sum
  }
}

/** @internal Per-search lookup table and scratch space for PQ and IVF-PQ. */
export class PQTable {
  offset = 0
  center = 0
  // Plain L2 scores are nonnegative and never need a second pass.
  cutoff = -1
  private norm2 = 0
  private buffer: Float64Array | undefined
  readonly values: Float64Array

  constructor(
    private readonly pq: ProductQuantizer,
    readonly query: Float32Array,
    readonly centers: Float32Array,
    readonly ip: boolean,
    private readonly cache: Float64Array | undefined,
  ) {
    this.values = new Float64Array(pq.M * pq.ksub)
  }

  get scratch(): Float64Array {
    return (this.buffer ??= new Float64Array(this.cache ? this.values.length : this.pq.d))
  }

  prepareQuery(offset: number) {
    this.offset = offset
    const { ip, pq, query, centers, values } = this
    if (ip || !centers.length) {
      pq.table(query, offset, values, ip)
      // One plain block already uses the same reduction order as flat search.
      if (ip && (centers.length || pq.M > 1)) {
        // Spherical IVF centroids add at most the query norm to the bound.
        const coarse = centers.length ? Math.sqrt(dot(query, offset, query, offset, pq.d)) : 0
        this.cutoff = Math.sqrt(Number.EPSILON) * pq.d * (pq.productBound(query, offset) + coarse)
      }
    } else if (this.cache) {
      this.norm2 = dot(query, offset, query, offset, pq.d)
      pq.table(query, offset, this.scratch, true)
    }
  }

  // Return the list's additive bias. Recheck scores at risk of losing
  // half their significant bits before pruning them from the shortlist.
  prepareList(list: number, coarseCost: number) {
    const { pq, query, offset, centers, cache, values: table } = this
    const base = list * pq.d
    this.center = base
    if (this.ip) {
      return -coarseCost
    }
    const scratch = this.scratch
    if (cache) {
      // ||q - c - r||² = ||q - c||² + (||r||² + 2 c·r) - 2 q·r
      const start = list * table.length
      for (let j = 0; j < table.length; j++) {
        table[j] = cache[start + j] - 2 * scratch[j]
      }
      this.cutoff = Math.sqrt(Number.EPSILON) * pq.d * (this.norm2 + coarseCost)
      return coarseCost
    }
    // Rounding q - c to float32 creates false ties and can overflow.
    // Here cancellation occurs before squaring, so square the relative cutoff.
    for (let j = 0; j < pq.d; j++) {
      scratch[j] = query[offset + j] - centers[base + j]
    }
    pq.table(scratch, 0, table, false)
    this.cutoff = Number.EPSILON * coarseCost
    return 0
  }
}

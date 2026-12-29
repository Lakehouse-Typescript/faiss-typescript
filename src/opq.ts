import { type TrainingOptions, sample, trainingOptions } from './kmeans.js'
import { finite, integer, l2, matrix, Random, type Vectors } from './math.js'
import { ProductQuantizer } from './pq.js'

export interface OPQOptions extends TrainingOptions {
  /** Alternating updates of the rotation and product codebooks. */
  opqIterations?: number
}

function identity(d: number) {
  const a = new Float64Array(d * d)
  for (let i = 0; i < d; i++) a[i * d + i] = 1
  return a
}

/** Each row of R defines one output coordinate. Reverse with R transpose. */
export function rotate(x: Float32Array, d: number, r: Float64Array, reverse = false): Float32Array {
  const y = new Float32Array(x.length)
  for (let i = 0; i < x.length; i += d) {
    for (let j = 0; j < d; j++) {
      let sum = 0
      if (reverse) {
        for (let k = 0; k < d; k++) sum += x[i + k] * r[k * d + j]
      } else {
        for (let k = 0; k < d; k++) sum += x[i + k] * r[j * d + k]
      }
      y[i + j] = sum
    }
  }
  finite(y)
  return y
}

// Spread high-variance coordinates across subquantizers before learning cross-axis rotations.
function balancedRotation(x: Float32Array, d: number, M: number) {
  const sums = new Float64Array(d),
    variance = new Float64Array(d)
  for (let i = 0; i < x.length; i += d) {
    for (let j = 0; j < d; j++) {
      const v = x[i + j]
      sums[j] += v
      variance[j] += v * v
    }
  }
  for (let j = 0; j < d; j++) variance[j] -= (sums[j] * sums[j]) / (x.length / d)
  const order = Array.from({ length: d }, (_, i) => i).sort((a, b) => variance[b] - variance[a])
  const r = new Float64Array(d * d)
  const projected = new Float32Array(x.length)
  for (let i = 0; i < d; i++) {
    const col = Math.floor(i / M),
      group = col % 2 ? M - 1 - (i % M) : i % M
    const axis = group * (d / M) + col
    r[axis * d + order[i]] = 1
    for (let j = 0; j < x.length; j += d) projected[j + axis] = x[j + order[i]]
  }
  return { balanced: r, projected }
}

function mixRows(a: Float64Array, width: number, i: number, j: number, c: number, s: number) {
  for (let k = 0; k < width; k++) {
    const u = a[i * width + k],
      v = a[j * width + k]
    a[i * width + k] = c * u + s * v
    a[j * width + k] = c * v - s * u
  }
}

/**
 * Solve the orthogonal Procrustes step by plane rotations. For each pair choose
 * the angle maximizing trace(G Y Z^T). Orthogonality follows from the product
 * of Givens rotations, including when the training matrix is rank deficient.
 * Shuffled blocks bound the cost of a sweep for high-dimensional embeddings.
 */
function optimize(r: Float64Array, y: Float32Array, z: Float32Array, d: number, rng: Random) {
  const order = Uint32Array.from({ length: d }, (_, i) => i)
  if (d > 64) {
    for (let i = d - 1; i > 0; i--) {
      const j = Math.floor(rng.next() * (i + 1))
      const v = order[i]
      order[i] = order[j]
      order[j] = v
    }
  }
  for (let start = 0; start < d; start += 64) {
    const axes = order.subarray(start, start + 64),
      w = axes.length
    const cross = new Float64Array(w * w)
    const update = identity(w)
    for (let t = 0; t < y.length; t += d) {
      for (let i = 0; i < w; i++) {
        const v = y[t + axes[i]]
        for (let j = 0; j < w; j++) cross[i * w + j] += v * z[t + axes[j]]
      }
    }
    for (let sweep = 0; sweep < 6; sweep++) {
      let changed = false
      for (let i = 0; i < w; i++) {
        for (let j = i + 1; j < w; j++) {
          const a = cross[i * w + i] + cross[j * w + j],
            b = cross[j * w + i] - cross[i * w + j]
          if (a >= 0 && Math.abs(b) <= 1e-9 * a) continue
          const norm = Math.hypot(a, b)
          const c = a / norm,
            s = b / norm
          mixRows(cross, w, i, j, c, s)
          mixRows(update, w, i, j, c, s)
          mixRows(r, d, axes[i], axes[j], c, s)
          changed = true
        }
      }
      if (!changed) break
    }
    const row = new Float64Array(w)
    for (let t = 0; t < y.length; t += d) {
      for (let i = 0; i < w; i++) row[i] = y[t + axes[i]]
      for (let i = 0; i < w; i++) {
        let sum = 0
        for (let j = 0; j < w; j++) sum += update[i * w + j] * row[j]
        y[t + axes[i]] = sum
      }
    }
  }
  finite(y)
}

function quantize(pq: ProductQuantizer, y: Float32Array) {
  const decoded = pq.decode(pq.encodeRows(y))
  const error = l2(y, 0, decoded, 0, y.length) / y.length
  return { decoded, error }
}

export class OPQMatrix {
  private rotation: Float64Array = new Float64Array(0)
  private model: ProductQuantizer | undefined
  private errors: number[] = []
  private readonly options: Required<TrainingOptions>
  readonly opqIterations: number

  constructor(
    readonly d: number,
    readonly M: number,
    readonly nbits = 8,
    options: OPQOptions = {},
  ) {
    const pq = new ProductQuantizer(d, M, nbits, options)
    this.options = trainingOptions(options, pq.ksub)
    this.opqIterations = integer(options.opqIterations ?? 5, 'opqIterations')
  }

  get isTrained(): boolean {
    return !!this.model
  }
  /** Row-major, orthogonal d by d transform. */
  get matrix(): Float64Array {
    this.ready()
    return this.rotation.slice()
  }
  /** Best mean squared training error at the baseline and after each update. */
  get trainingErrors(): readonly number[] {
    return this.errors.slice()
  }

  get quantizer(): ProductQuantizer {
    this.ready()
    return ProductQuantizer.fromCentroids(this.d, this.M, this.nbits, this.model!.centroids)
  }

  train(vectors: Vectors): this {
    const { d, M, nbits, options } = this
    const x = sample(matrix(vectors, d), d, 1 << nbits, options)
    const rng = new Random(options.seed)
    let r = identity(d),
      y: Float32Array = x.slice()
    let pq = new ProductQuantizer(d, M, nbits, options)
    pq.fit(x)
    let { decoded, error } = quantize(pq, x)
    const errors = [error]
    if (M > 1 && M < d && error > 0) {
      const { balanced, projected } = balancedRotation(x, d, M)
      const alternative = new ProductQuantizer(d, M, nbits, options)
      alternative.fit(projected)
      const trial = quantize(alternative, projected)
      if (trial.error < error) {
        r = balanced
        y = projected
        pq = alternative
        decoded = trial.decoded
        error = trial.error
        if (error === 0) errors.push(0)
      }
    }
    let bestR = r.slice(),
      bestPQ = pq,
      bestError = error
    for (let i = 0; i < this.opqIterations && error > 0; i++) {
      optimize(r, y, decoded, d, rng)
      const next = new ProductQuantizer(d, M, nbits, {
        ...options,
        iterations: Math.min(4, options.iterations),
      })
      next.fit(y, pq.centroids)
      const trial = quantize(next, y)
      pq = next
      decoded = trial.decoded
      error = trial.error
      if (error < bestError) {
        bestError = error
        bestR = r.slice()
        bestPQ = pq
      }
      errors.push(bestError)
    }
    this.rotation = bestR
    this.model = bestPQ
    this.errors = errors
    return this
  }

  private ready() {
    if (!this.isTrained) throw new Error('Train the OPQ matrix first')
  }

  apply(vectors: Vectors): Float32Array {
    this.ready()
    return rotate(matrix(vectors, this.d), this.d, this.rotation)
  }

  reverseTransform(vectors: Vectors): Float32Array {
    this.ready()
    return rotate(matrix(vectors, this.d), this.d, this.rotation, true)
  }
}

import { dot, integer, l2, nearest, normalizeRow, Random } from './math.js'

export interface TrainingOptions {
  /** Reproducible 32-bit seed. */
  seed?: number
  /** Maximum number of Lloyd updates. */
  iterations?: number
  /** Uniform training sample size. Always use at least one row per centroid. */
  maxTrainingPoints?: number
}

export function trainingOptions(options: TrainingOptions, k: number): Required<TrainingOptions> {
  return {
    seed: integer(options.seed ?? 1234, 'seed', 0, 0xffffffff),
    iterations: integer(options.iterations ?? 12, 'iterations'),
    maxTrainingPoints: integer(
      options.maxTrainingPoints ?? Math.max(4096, Math.min(65536, k * 32), k),
      'maxTrainingPoints',
      k,
    ),
  }
}

export function sample(
  x: Float32Array,
  d: number,
  k: number,
  options: Required<TrainingOptions>,
): Float32Array {
  const n = x.length / d,
    limit = options.maxTrainingPoints
  if (n < k) throw new RangeError(`Training needs at least ${k} vectors, received ${n}`)
  if (n <= limit) return x
  const rng = new Random(options.seed)
  const result = x.slice(0, limit * d)
  for (let i = limit; i < n; i++) {
    const j = Math.floor(rng.next() * (i + 1))
    if (j < limit) result.set(x.subarray(i * d, (i + 1) * d), j * d)
  }
  return result
}

/** Squared-distance seeding, with angular assignments for spherical coarse quantizers. */
function seedCenters(x: Float32Array, d: number, k: number, rng: Random, spherical: boolean): Float32Array {
  const n = x.length / d
  const centers = new Float32Array(k * d)
  const best = new Float64Array(n).fill(Infinity)
  let row = Math.floor(rng.next() * n)
  for (let c = 0; c < k; c++) {
    centers.set(x.subarray(row * d, (row + 1) * d), c * d)
    if (spherical) normalizeRow(centers, c * d, d)
    if (c + 1 === k) break
    let sum = 0
    for (let i = 0; i < n; i++) {
      const distance = spherical
        ? Math.max(0, Math.sqrt(dot(x, i * d, x, i * d, d)) - dot(x, i * d, centers, c * d, d))
        : l2(x, i * d, centers, c * d, d)
      best[i] = Math.min(best[i], distance)
      sum += best[i]
    }
    if (sum === 0) {
      row = (row + 1) % n
    } else {
      let target = rng.next() * sum
      row = 0
      while (row < n - 1 && target >= best[row]) target -= best[row++]
    }
  }
  return centers
}

/** Warm starts keep a codebook close to the previous OPQ assignment. */
export function kmeans(
  x: Float32Array,
  d: number,
  k: number,
  iterations: number,
  rng: Random,
  spherical = false,
  initial?: Float32Array,
): Float32Array {
  const n = x.length / d
  const centers = initial?.slice() ?? seedCenters(x, d, k, rng, spherical)
  const sums = new Float64Array(k * d)
  const sizes = new Uint32Array(k)
  const assignments = new Int32Array(n).fill(-1)
  const errors = new Float64Array(n)
  for (let step = 0; step < iterations; step++) {
    let changed = false
    sums.fill(0)
    sizes.fill(0)
    for (let i = 0; i < n; i++) {
      const c = nearest(x, i * d, centers, 0, d, k, spherical)
      if (assignments[i] !== c) changed = true
      assignments[i] = c
      errors[i] = spherical
        ? Math.max(0, Math.sqrt(dot(x, i * d, x, i * d, d)) - dot(x, i * d, centers, c * d, d))
        : l2(x, i * d, centers, c * d, d)
      sizes[c]++
      for (let j = 0; j < d; j++) sums[c * d + j] += x[i * d + j]
    }
    if (!changed) break
    for (let c = 0; c < k; c++) {
      if (sizes[c]) {
        for (let j = 0; j < d; j++) centers[c * d + j] = sums[c * d + j] / sizes[c]
      } else {
        // Move unused centroids to distinct rows with the largest current errors.
        let farthest = 0
        for (let i = 1; i < n; i++) if (errors[i] > errors[farthest]) farthest = i
        centers.set(x.subarray(farthest * d, (farthest + 1) * d), c * d)
        errors[farthest] = -1
      }
      if (spherical) normalizeRow(centers, c * d, d)
    }
  }
  return centers
}

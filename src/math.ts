export type Metric = 'l2' | 'ip' | 'cosine'
export type Vector = readonly number[] | Float32Array | Float64Array
/** A single vector, a flat row-major buffer, or a batch of rows. */
export type Vectors = Vector | readonly Vector[]
export type Ids = ArrayLike<number>

export function integer(n: number, name: string, min = 1, max = 0x7fffffff): number {
  if (!Number.isSafeInteger(n) || n < min || n > max) {
    throw new RangeError(`${name} must be an integer from ${min} to ${max}`)
  }
  return n
}

export function metricType(metric: Metric): Metric {
  if (metric !== 'l2' && metric !== 'ip' && metric !== 'cosine') {
    throw new RangeError("metric must be 'l2', 'ip' or 'cosine'")
  }
  return metric
}

export function finite(x: Float32Array | Float64Array): void {
  for (let i = 0; i < x.length; i++) {
    if (!Number.isFinite(x[i])) throw new RangeError(`Expected a finite component at position ${i}`)
  }
}

function vector(x: unknown): x is Vector {
  return Array.isArray(x) || x instanceof Float32Array || x instanceof Float64Array
}

/** Validate the entire batch before changing an index. Float32 buffers can be read in place. */
export function matrix(input: Vectors, d: number, normalize = false): Float32Array {
  let x: Float32Array
  if (input instanceof Float32Array) {
    x = normalize ? input.slice() : input
  } else if (Array.isArray(input) && input.length && vector(input[0])) {
    x = new Float32Array(input.length * d)
    for (let i = 0; i < input.length; i++) {
      const row = input[i]
      if (!vector(row) || row.length !== d) throw new RangeError(`Row ${i} must have dimension ${d}`)
      for (let j = 0; j < d; j++) {
        if (typeof row[j] !== 'number') throw new TypeError('Vector components must be numbers')
        x[i * d + j] = row[j]
      }
    }
  } else {
    if (!vector(input)) throw new TypeError('Expected a vector or a batch of vectors')
    if (Array.isArray(input)) {
      for (let i = 0; i < input.length; i++) {
        if (typeof input[i] !== 'number') throw new TypeError('Vector components must be numbers')
      }
    }
    x = new Float32Array(input)
  }
  if (x.length % d) throw new RangeError(`Vector length must be a multiple of dimension ${d}`)
  finite(x)
  if (normalize) {
    for (let i = 0; i < x.length; i += d) normalizeRow(x, i, d)
  }
  return x
}

export function normalizeRow(x: Float32Array, start: number, d: number) {
  const norm = Math.sqrt(dot(x, start, x, start, d))
  if (norm) {
    for (let j = start; j < start + d; j++) x[j] /= norm
  }
}

/** Normalize each row of a copy, leaving zero vectors at zero. */
export function normalizeL2(input: Vectors, d: number): Float32Array {
  return matrix(input, integer(d, 'd'), true)
}

export function l2(a: Float32Array | Float64Array, i: number, b: Float32Array, j: number, d: number): number {
  let s0 = 0,
    s1 = 0,
    s2 = 0,
    s3 = 0
  const end = i + d
  for (; i + 3 < end; i += 4, j += 4) {
    const x = a[i] - b[j],
      y = a[i + 1] - b[j + 1],
      z = a[i + 2] - b[j + 2],
      w = a[i + 3] - b[j + 3]
    s0 += x * x
    s1 += y * y
    s2 += z * z
    s3 += w * w
  }
  for (; i < end; i++, j++) {
    const x = a[i] - b[j]
    s0 += x * x
  }
  return s0 + s1 + (s2 + s3)
}

export function dot(
  a: Float32Array | Float64Array,
  i: number,
  b: Float32Array,
  j: number,
  d: number,
): number {
  let s0 = 0,
    s1 = 0,
    s2 = 0,
    s3 = 0
  const end = i + d
  for (; i + 3 < end; i += 4, j += 4) {
    s0 += a[i] * b[j]
    s1 += a[i + 1] * b[j + 1]
    s2 += a[i + 2] * b[j + 2]
    s3 += a[i + 3] * b[j + 3]
  }
  for (; i < end; i++, j++) s0 += a[i] * b[j]
  return s0 + s1 + (s2 + s3)
}

export function cost(ip: boolean, a: Float32Array, i: number, b: Float32Array, j: number, d: number): number {
  return ip ? -dot(a, i, b, j, d) : l2(a, i, b, j, d)
}

// Float32 normalization can put a dot product a few ULPs outside [-1, 1].
// Bound it before selecting top k so ties use the score the caller sees.
export function clampCosine(value: number): number {
  return Math.max(-1, Math.min(1, value))
}

export function nearest(
  x: Float32Array,
  offset: number,
  centers: Float32Array,
  start: number,
  d: number,
  k: number,
  ip = false,
): number {
  let best = Infinity,
    index = 0
  // Four-coordinate PQ blocks are common. Load the query once per codebook.
  if (!ip && d === 4) {
    const a = x[offset],
      b = x[offset + 1],
      c = x[offset + 2],
      e = x[offset + 3]
    for (let i = 0; i < k; i++) {
      const j = start + i * 4
      const u = a - centers[j],
        v = b - centers[j + 1],
        w = c - centers[j + 2],
        z = e - centers[j + 3]
      const distance = u * u + v * v + (w * w + z * z)
      if (distance < best) {
        best = distance
        index = i
      }
    }
    return index
  }
  for (let i = 0; i < k; i++) {
    const distance = cost(ip, x, offset, centers, start + i * d, d)
    if (distance < best) {
      best = distance
      index = i
    }
  }
  return index
}

export function grow<
  T extends Float32Array | Float64Array | Uint8Array | Uint32Array | Int32Array | BigInt64Array,
>(data: T, length: number): T {
  if (length <= data.length) return data
  const next = new (data.constructor as new (n: number) => T)(
    Math.max(length, 16, Math.ceil(data.length * 1.5)),
  )
  new Uint8Array(next.buffer).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
  return next
}

export class Random {
  constructor(public state: number) {
    integer(state, 'seed', 0, 0xffffffff)
  }

  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0
    let t = this.state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

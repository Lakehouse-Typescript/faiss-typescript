import test from 'node:test'
import assert from 'node:assert/strict'
import { IndexFlatIP, ProductQuantizer, OPQMatrix, IndexPQ } from 'faiss-typescript'
import { vectors } from '../scripts/data.mjs'

function mse(a, b) {
  return a.reduce((s, v, j) => s + (v - b[j]) ** 2, 0) / a.length
}

for (let bits = 1; bits <= 8; bits++) {
  test(`packed ${bits}-bit codes, byte boundaries and independent lookup tables`, () => {
    const M = 5,
      d = 10,
      K = 2 ** bits
    const centers = Float32Array.from({ length: K * d }, (_, i) => Math.floor(i / 2))
    const pq = ProductQuantizer.fromCentroids(d, M, bits, centers)
    const x = Float32Array.from({ length: 127 * d }, (_, i) => {
      const coord = Math.floor(i / 2)
      return (coord % M) * K + ((coord * 37 + 17) % K)
    })
    const codes = pq.computeCodes(x)
    assert.equal(pq.codeSize, Math.ceil((M * bits) / 8))
    assert.equal(codes.length, pq.codeSize * 127)
    assert.deepEqual(pq.decode(codes), x)
    const q = vectors(2, d)
    const distances = pq.computeDistanceTable(q),
      products = pq.computeInnerProductTable(q)
    assert.equal(distances.length, 2 * M * K)
    for (let i = 0; i < 127; i++) {
      let word = 0n
      for (let j = pq.codeSize - 1; j >= 0; j--) word = word * 256n + BigInt(codes[i * pq.codeSize + j])
      for (let m = 0; m < M; m++) {
        const c = Number(word % BigInt(K))
        assert.equal(c, x[i * d + m * 2] - m * K)
        word >>= BigInt(bits)
        for (let j = 0; j < 2; j++) {
          const idx = j * M * K + m * K + c
          const u = q[j * d + 2 * m],
            v = q[j * d + 2 * m + 1],
            a = x[i * d + m * 2]
          assert.equal(distances[idx], (u - a) ** 2 + (v - a) ** 2)
          assert.equal(products[idx], 0 + u * a + v * a)
        }
      }
      assert.equal(word, 0n)
    }
    centers.fill(NaN)
    pq.centroids.fill(NaN)
    assert.deepEqual(pq.decode(codes), x)
  })
}

test('four-coordinate L2 tables preserve block offsets and pairwise rounding', () => {
  const books = Float32Array.of(0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5)
  const pq = ProductQuantizer.fromCentroids(8, 2, 1, books)
  const queries = [
    [2 ** 27, 0, 1.25, 1.25, 8, 7, 6, 5],
    [1, 2, 3, 4, 5, 6, 7, 8],
  ]
  const distances = pq.computeDistanceTable(queries)
  // Adding the two small squares separately would lose both of them.
  assert.equal(distances[0], 2 ** 54 + 4)
  assert.deepEqual(distances.subarray(2), Float64Array.of(20, 0, 30, 0, 0, 20))
})

test('four-coordinate inner product tables match flat scores for every query and centroid', () => {
  const d = 12
  const queries = vectors(4, d, 19)
  queries.set([1, 1, 1, 1, -0, -0, -0, -0])
  for (const bits of [1, 4, 6, 8]) {
    const k = 2 ** bits
    const books = vectors(k, d, bits)
    // A left-to-right sum would give 1 instead of 0. The next block tests signed zero.
    books.set([2 ** 60, 1, -(2 ** 60), 1])
    books.set([1, 1, 1, 1], k * 4)
    const pq = ProductQuantizer.fromCentroids(d, 3, bits, books)
    const actual = pq.computeInnerProductTable(queries)
    const expected = new Float64Array(actual.length)
    for (let m = 0; m < 3; m++) {
      const flat = new IndexFlatIP(4).add(books.subarray(m * k * 4, (m + 1) * k * 4))
      for (let i = 0; i < queries.length; i += d) {
        const start = i + m * 4
        const { labels, distances } = flat.search(queries.subarray(start, start + 4), k)
        for (let j = 0; j < k; j++) {
          expected[((i / d) * 3 + m) * k + labels[j]] = distances[j]
        }
      }
    }
    assert.deepEqual(actual, expected)
  }
})

test('k-means training is deterministic and compression improves with a larger codebook', () => {
  const x = vectors(1200, 12),
    q = vectors(200, 12, 64)
  const learn = (bits) => new ProductQuantizer(12, 4, bits, { seed: 0, maxTrainingPoints: 640 }).train(x)
  const large = learn(6),
    small = learn(2)
  assert.deepEqual(large.centroids, learn(6).centroids)
  assert.ok(mse(large.decode(large.computeCodes(q)), q) < 0.3 * mse(small.decode(small.computeCodes(q)), q))
  assert.deepEqual(large.computeCodes([]), new Uint8Array())
  assert.deepEqual(large.decode(new Uint8Array()), new Float32Array())
})

test('PQ training supports repeated values, singleton coordinates and minimum sample count', () => {
  const x = Float32Array.from({ length: 512 }, (_, i) => i % 2)
  const pq = new ProductQuantizer(2, 2).train(x)
  assert.deepEqual(pq.decode(pq.computeCodes(x)), x)
  assert.throws(() => pq.train(x.slice(2)), /at least 256/)
  assert.deepEqual(pq.decode(pq.computeCodes(x)), x)
})

test('OPQ reduces distortion on uneven data and remains orthogonal on unseen rows', () => {
  const fixture = (n, seed) => vectors(n, 12, seed).map((v, i) => v * (i % 12 < 3 ? 10 : 1))
  const x = fixture(1000, 22),
    q = fixture(300, 81)
  const baseline = new ProductQuantizer(12, 3, 4).train(x)
  const opq = new OPQMatrix(12, 3, 4).train(x)
  const transformed = opq.apply(q)
  const model = opq.quantizer
  const decoded = opq.reverseTransform(model.decode(model.computeCodes(transformed)))
  const ratio = mse(decoded, q) / mse(baseline.decode(baseline.computeCodes(q)), q)
  assert.ok(ratio < 0.4, `OPQ to PQ error ratio ${ratio}`)
  assert.ok(mse(opq.reverseTransform(transformed), q) < 1e-12)
  const r = opq.matrix
  for (let i = 0; i < 12; i++)
    for (let j = 0; j < 12; j++) {
      let value = 0
      for (let t = 0; t < 12; t++) value += r[i * 12 + t] * r[j * 12 + t]
      assert.ok(Math.abs(value - Number(i === j)) < 1e-11)
    }
  const loss = opq.trainingErrors
  assert.equal(loss.length, 6)
  assert.ok(loss.at(-1) < loss[0])
  assert.ok(loss.every((v, i) => i === 0 || v <= loss[i - 1]))
  const index = new IndexPQ(12, 3, 4, { opq: true }).train(x).add(q)
  assert.deepEqual(index.codes, model.computeCodes(transformed))
  assert.deepEqual(index.rotationMatrix, r)
  assert.deepEqual(index.reconstruct(0), decoded.slice(0, 12))
  r.fill(0)
  assert.deepEqual(opq.apply(q), transformed)
})

test('OPQ handles zero, rank deficient and high-dimensional training batches', () => {
  for (const d of [1, 8, 68]) {
    const x = Float32Array.from({ length: d * 120 }, (_, i) =>
      d === 1 ? 0 : Math.sin(Math.floor(i / d)) * (i % d),
    )
    const opq = new OPQMatrix(d, d === 1 ? 1 : 4, 2, { opqIterations: 2 }).train(x)
    assert.ok(mse(opq.reverseTransform(opq.apply(x)), x) < 1e-10)
    assert.ok(opq.trainingErrors.every(Number.isFinite))
  }
})

test('quantizers reject invalid layouts, training parameters and partial codes', () => {
  for (const [d, m, bits] of [
    [0, 1, 1],
    [5, 2, 4],
    [3, 0, 3],
    [2, 1, 9],
    [2, 1, 0],
    [2, 1, 1.5],
  ]) {
    assert.throws(() => new ProductQuantizer(d, m, bits))
  }
  const pq = new ProductQuantizer(6, 3, 4)
  assert.throws(() => pq.computeCodes([1, 2, 3, 4, 5, 6]), /Train/)
  assert.throws(() => new OPQMatrix(4, 2, 1).apply([1, 2, 3, 4]), /Train/)
  assert.throws(() => ProductQuantizer.fromCentroids(4, 2, 2, new Float32Array(4)))
  assert.throws(() => new ProductQuantizer(2, 1, 3, { maxTrainingPoints: 4 }))
  assert.throws(() => new ProductQuantizer(2, 1, 3, { iterations: 0 }))
  assert.throws(() => new ProductQuantizer(2, 1, 3, { seed: -1 }))
  pq.train(vectors(32, 6))
  assert.throws(() => pq.decode(new Uint8Array(3)), /complete/)
})

test('OPQ reports zero final loss when variance balancing alone reaches exact reconstruction', () => {
  const x = [
    [1, 1, 0, 0],
    [1, -1, 0, 0],
    [-1, 1, 0, 0],
    [-1, -1, 0, 0],
  ]
  const opq = new OPQMatrix(4, 2, 1).train(x)
  assert.ok(opq.trainingErrors[0] > 0)
  assert.equal(opq.trainingErrors.at(-1), 0)
  const pq = opq.quantizer
  assert.deepEqual(opq.reverseTransform(pq.decode(pq.computeCodes(opq.apply(x)))), new Float32Array(x.flat()))
})

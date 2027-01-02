import { finite, nearest } from './math.js'

/** Assign each row to a coarse centroid and subtract it before PQ coding. */
export function residuals(x: Float32Array, centers: Float32Array, d: number, ip: boolean) {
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

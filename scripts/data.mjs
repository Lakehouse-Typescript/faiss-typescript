// Seeded fixtures with independent training, database and query streams.
export function random(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed / 4294967296
  }
}

export function vectors(n, d, seed = 42) {
  const rng = random(seed)
  return Float32Array.from({ length: n * d }, () => 2 * rng() - 1)
}

export function recall(labels, expected, k) {
  let hits = 0
  for (let i = 0; i < labels.length; i += k) {
    const truth = new Set(expected.subarray(i, i + k))
    for (let j = i; j < i + k; j++) if (labels[j] !== -1 && truth.has(labels[j])) hits++
  }
  return hits / labels.length
}

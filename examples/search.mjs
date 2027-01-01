// Run `npm run demo` from the repository root.

import { IndexFlatCosine, IndexIVFPQ, IndexHNSWFlat, deserializeIndex } from 'faiss-typescript'

// A small catalog with a durable ID per row.
const products = new Map([
  [10, 'Sketchbook'],
  [20, 'Pencil'],
  [30, 'Backpack'],
])
const exact = new IndexFlatCosine(3)
exact.addWithIds(
  [
    [1, 0, 0],
    [0.8, 0.6, 0],
    [0, 0, 1],
  ],
  Array.from(products.keys()),
)
const matches = exact.search([1, 0.1, 0], 2)
for (let i = 0; i < matches.labels.length; i++) {
  console.log(products.get(matches.labels[i]), matches.distances[i].toFixed(3))
}

// Row-major float32 embeddings, two queries and two search strategies.
const d = 16
const rows = Float32Array.from({ length: 512 * d }, (_, i) => Math.sin(0.37 * i) + Math.cos(0.00031 * i * i))
const queries = rows.slice(0, 2 * d)
const graph = new IndexHNSWFlat(d, 12).add(rows)
const compressed = new IndexIVFPQ(d, 16, 4, 4, { opq: 3, nprobe: 4, storeVectors: true })
compressed.train(rows).add(rows)
const restored = deserializeIndex(compressed.serialize())
console.log('HNSW top three per query', graph.search(queries, 3).labels)
console.log('IVF-PQ top three per query', restored.search(queries, 3, { rerank: 32 }).labels)

# FAISS TypeScript - Vector search with HNSW and product quantization

Search dense vectors in Node.js and browsers. This independent TypeScript library provides exact nearest neighbors, HNSW, product quantization, residual IVF-PQ and learned OPQ rotations. It ships as ESM with TypeScript declarations and zero runtime dependencies.

Node.js 20+ · [Quick start](#start-with-exact-search) · [Install from source](#install-from-source) · [Combine text and vector matches](#combine-text-and-vector-matches) · [API and tuning](https://github.com/Lakehouse-Typescript/faiss-typescript/blob/main/GUIDE.md) · [Runnable example](examples/search.mjs) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Start with exact search

From the source directory, use Node.js 20 or newer.

```sh
npm ci
npm run build
npm run demo
```

Run this snippet from the package root or from an application with the package installed.

```js
import { IndexFlatL2 } from 'faiss-typescript'

const index = new IndexFlatL2(2)
index.addWithIds([[1, 0], [2, 0], [0, 4]], [42, 7, 9])

const { labels, distances } = index.search([1, 0], 2)
console.log([...labels])    // [42, 7]
console.log([...distances]) // [0, 1]
```

Use `IndexFlatIP` for maximum inner product and `IndexFlatCosine` for cosine similarity. A flat `Float32Array` can hold one vector or a row-major batch. A search over `n` queries returns `n * k` labels and scores, with each query's best match first.

For signed 64-bit keys, [`IndexFlat64`](GUIDE.md#exact-search-with-signed-64-bit-ids) accepts `bigint` IDs, supports updates by ID and returns a validity mask so every signed value can identify a vector.

## Choose an index

| Goal | Constructor | Main tradeoff |
| --- | --- | --- |
| Exact results and a recall reference | `new IndexFlatL2(d)` | Scans every stored vector |
| High recall with incremental inserts | `new IndexHNSWFlat(d, 16)` | Stores full vectors and graph edges |
| Small, fixed-width codes | `new IndexPQ(d, M, 8)` | Scores all codes using lookup tables |
| Scan a subset of compressed vectors | `new IndexIVFPQ(d, 128, M, 8)` | `nprobe` controls how many lists to visit |
| Improve reconstruction for uneven data | `{ opq: true }` on either PQ index | Learns and applies an orthogonal transform |

For product quantization, choose `M` that divides `d`. Each row occupies `ceil(M * nbits / 8)` code bytes. The codebooks, IVF assignments, graph, IDs and optional reranking storage have separate costs.

## Train, search and save

Here `training`, `database` and `queries` are row-major buffers of 128-dimensional vectors. Supply at least 256 training rows for this configuration. A representative sample of several thousand rows gives the codebooks more examples.

```js
import { IndexIVFPQ, deserializeIndex } from 'faiss-typescript'

const index = new IndexIVFPQ(128, 128, 32, 8, {
  nprobe: 12,
  opq: true,
  storeVectors: true,
})

index.train(training).add(database)
const saved = index.serialize()
const restored = deserializeIndex(saved)
const hits = restored.search(queries, 10, { rerank: 100 })
```

Reranking uses the original float32 search vectors to rescore a shortlist. For compact storage, use the defaults and call `search(queries, 10)`. Snapshots use the library's own versioned `FTS1` binary format and travel between Node and browsers.

## Combine text and vector matches

Keep the same document IDs in both indexes. The [LakeFlow search example](https://github.com/Lakehouse-Typescript/lakeflow-typescript/blob/main/docs/search.md) merges a cosine ranking with [Lucene](https://github.com/Lakehouse-Typescript/lucene-typescript) text hits and shows the contribution from each list.

## Verify and benchmark

```sh
npm test
npm run typecheck
npm run test:package
npm run test:browser
npm run benchmark
npm pack
```

`npm pack` creates a local archive for another application's `npm install`. The [guide](GUIDE.md) includes native Faiss comparisons, benchmark settings and worked examples for filters, codebooks, snapshots and performance tuning.

## Install from source

Run these commands from the repository root to test the package in a temporary project. The final command prints `IndexFlatL2`, confirming that the installed package exports it.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { IndexFlatL2 } from 'faiss-typescript'; console.log(IndexFlatL2.name)")
```

# Vector search guide

[Project overview](README.md) · [Quick start](README.md#start-with-exact-search)

[Input and result layout](#input-and-result-layout) · [Lifecycle and numeric IDs](#lifecycle-and-numeric-ids) · [Exact search with signed 64-bit IDs](#exact-search-with-signed-64-bit-ids) · [HNSW](#hnsw) · [Product quantization](#product-quantization) · [Residual IVF-PQ](#residual-ivf-pq) · [Optimized product quantization](#optimized-product-quantization) · [Factory and snapshots](#factory-and-snapshots) · [Verification](#verification)

## Input and result layout

Every index takes the dimension `d` at construction. Pass a `number[]`, `Float32Array`, `Float64Array` or an array of such rows. Each coordinate must be finite after conversion to float32. Flat buffers contain complete rows in sequence. A row-major `Float32Array` gives the shortest path through validation. Indexes own the data they retain.

| Metric | Value returned in `distances` | Order | Missing score |
| --- | --- | --- | --- |
| `'l2'` | Squared Euclidean distance | Smallest first | `Infinity` |
| `'ip'` | Inner product | Largest first | `-Infinity` |
| `'cosine'` | Cosine similarity | Largest first | `-Infinity` |

Cosine mode normalizes a copy of each row before training, insertion and search. A zero row stays zero. Compressed cosine search also accounts for the length of the decoded approximation. Search clamps cosine scores to `[-1, 1]` before ranking, so ties at either endpoint favor the smaller ID. `normalizeL2(rows, d)` returns a fresh, row-major float32 buffer for explicit normalization.

For numeric IDs, `search(queries, k, options?)` returns `{ labels, distances }`. Both arrays are `Float64Array` so they hold safe integer IDs and double-precision scores. For query `i` and rank `j`, read position `i * k + j`. Ranks start at zero. Label `-1` marks a missing match. Equal scores among candidates favor the smaller ID.

```js
import { IndexFlatIP } from 'faiss-typescript'

const index = new IndexFlatIP(2)
index.add([[1, 0], [0, 1], [1, 1]], [100, 200, 300])
const queries = new Float32Array([1, 0, 0, 1])
const out = { labels: new Float64Array(4), distances: new Float64Array(4) }

index.searchInto(queries, 2, out, { filter: id => id !== 200 })
console.log([...out.labels]) // [100, 300, 300, 100]
```

Use disjoint views of exactly `queries * k` output elements for `searchInto`. A filter receives an external ID and returns a boolean. Use a synchronous predicate and finish the search before reusing or mutating the index. HNSW can traverse filtered vertices to reach eligible results.

## Lifecycle and numeric IDs

- `d`, `metric`, `kind`, `ntotal` and `isTrained` describe the index.
- `train(rows)` fits the codebooks of an empty compressed index. Flat and HNSW are ready on construction.
- `add(rows)` assigns sequential IDs starting at the current row count and skips IDs already in use. `addWithIds(rows, ids)` and `add(rows, ids)` accept one unique nonnegative JavaScript safe integer per vector.
- `reconstruct(id)` returns an owned float32 row. Flat and HNSW return the stored search vector. PQ and IVF-PQ return a decoded approximation, including the inverse OPQ rotation.
- `reset()` empties the index and preserves trained parameters. To train new codebooks, reset and call `train` again.
- `IndexFlat.rangeSearch(queries, threshold)` returns `{ lims, labels, distances }`. Matches for query `i` occupy `[lims[i], lims[i + 1])` in insertion order. The comparison is strict, below the squared L2 threshold or above the similarity threshold.

## Exact search with signed 64-bit IDs

Use `IndexFlat64(d, metric)` for signed 64-bit keys from a database or columnar file. Pass a `BigInt64Array` or an array of `bigint` IDs to `add` and `upsert`. Each batch uses unique IDs. `add` accepts new IDs and `upsert` also replaces the vector for an existing ID. Both validate the full batch before changing any rows.

```js
import { IndexFlat64 } from 'faiss-typescript'

const index = new IndexFlat64(2, 'l2')
index.add([[4, 4], [2, 2]], [-1n, 9007199254740993n])
index.upsert([2, 2], [-1n])
const restored = IndexFlat64.deserialize(index.serialize())
const hits = restored.search([2, 2], 3)
console.log([...hits.labels]) // [-1n, 9007199254740993n, -1n]
console.log([...hits.valid])  // [1, 1, 0]
```

Results use the same row-major layout and scores as `IndexFlat`. Equal scores favor the smaller signed ID. `labels` is a `BigInt64Array` and `valid` is a `Uint8Array`. Check `valid[i] === 1` to distinguish a real `-1n` from padding. Filters and `reconstruct(id)` use `bigint`. Use `IndexFlat64.deserialize` for the signed snapshot format and `deserializeIndex` for numeric indexes.

### Index Arrow batches

Pass an `arrow-typescript` table or record batch to `addArrow`. For a Lance dataset
with an `int64` ID and a three-dimensional embedding, scan just the two fields
needed by the index.

```ts
import { IndexFlat64 } from 'faiss-typescript'

const index = new IndexFlat64(3, 'l2')
for await (const batch of dataset.scanBatches([idField, vectorField])) {
  index.addArrow(batch, { id: 'id', vector: 'embedding', nulls: 'skip' })
}
```

Use a signed `int64` ID and a list, large list or fixed-size list of Float16,
Float32 or Float64 coordinates. The index stores its own Float32 copy. Dense
Float32 fixed-size lists feed the index directly from the coordinate buffer.
Sliced inputs retain their offsets. Each call validates the entire input before
adding any labels.

The default `nulls: 'error'` requires every embedding. Use `'skip'` to keep
only rows with an embedding. Every present vector needs exactly `index.d`
finite coordinates. For mixed text and vector search, [Lakesearch](https://github.com/Lakehouse-Typescript/lakesearch-typescript/blob/main/GUIDE.md#search-a-lance-snapshot)
can also fetch the original documents in final rank order.

## HNSW

```js
import { IndexHNSWFlat } from 'faiss-typescript'

const graph = new IndexHNSWFlat(128, 16, {
  metric: 'cosine', efConstruction: 120, efSearch: 64, seed: 1234,
})
graph.add(database)
const result = graph.search(queries, 10, { efSearch: 100 })
```

A seeded geometric distribution assigns node levels. Search descends greedily through the upper levels, then explores a bounded set of candidates at the base. Neighbor selection favors distinct directions. Base links between consecutive insertions keep clusters and duplicate vectors reachable during pruning. The graph lives in contiguous typed arrays. Search uses a visited epoch per row and priority queues shared across queries in a batch.

| Setting | Default | Effect |
| --- | --- | --- |
| `M` | 16 | Upper-level degree limit, 2 to 512. The base limit is `2 * M` |
| `efConstruction` | `max(100, M)` | Number of candidates considered during insertion, at least `M` |
| `efSearch` | 64 | Search width, raised to at least `k`. Set on the index or per call |
| `seed` | 1234 | Unsigned 32-bit seed for the graph levels |

Increase `efSearch` first to improve recall on a built graph. When `k` or `efSearch` reaches `ntotal`, unfiltered searches scan the stored vectors directly for exact results. Filtered searches keep graph traversal order. Use `maxLevel`, `levelOf(id)` and `neighbors(id, level)` to inspect its structure. See the [HNSW paper](https://arxiv.org/abs/1603.09320) for the graph algorithm.

## Product quantization

```js
import { ProductQuantizer } from 'faiss-typescript'

const pq = new ProductQuantizer(128, 32, 6, { seed: 7, iterations: 12 })
pq.train(training)
const codes = pq.computeCodes(database)
const reconstructed = pq.decode(codes)
console.log(pq.codeSize) // 24 bytes per vector
```

`M` equal contiguous blocks each use a separate codebook. A block has `dsub = d / M` coordinates and `ksub = 2 ** nbits` centroids. Choose 1 to 8 bits per block, with 8 as the default. Each row starts on a byte boundary. The first code occupies the least significant bits of byte zero and the last byte uses zero padding.

The `centroids` getter returns a copy in `[M, ksub, dsub]` order. Use `ProductQuantizer.fromCentroids(d, M, nbits, centroids)` to reuse learned tables. `computeDistanceTable` and `computeInnerProductTable` return `[query, M, ksub]` buffers. Asymmetric distance computation sums one table entry per block and ranks the result directly from packed codes. The [Faiss product quantizer reference](https://faiss.ai/cpp_api/struct/structfaiss_1_1ProductQuantizer.html) describes the layout.

For a searchable compressed index use `new IndexPQ(d, M, nbits, options)`. Read `codes`, `quantizer` and `rotationMatrix` for detached copies of the model data.

For inner product and cosine, large terms with opposite signs can hide a small score when the block scores are added. PQ and IVF-PQ estimate the size of those terms from the query and the largest absolute codebook value in each coordinate. IVF-PQ also accounts for the coarse centroid. When the score is small relative to that estimate, search recomputes the dot product from the packed code before selecting candidates. This also works with `storeVectors` off and can cost more when many scores are near zero.

### Training

Supply at least `K = max(2 ** nbits, nlist)` examples, using `nlist = 0` for plain PQ. Choose training examples that reflect future queries and database rows. The trainer samples uniformly using a seeded reservoir, initializes with distance-weighted k-means++ and runs Lloyd updates. Empty clusters receive high-error training rows.

| Option | Default | Meaning |
| --- | --- | --- |
| `seed` | 1234 | Unsigned 32-bit seed |
| `iterations` | 12 | Maximum Lloyd updates per codebook |
| `maxTrainingPoints` | `max(K, 4096, min(65536, 32 * K))` | Training reservoir capacity, at least `K` |
| `opq` | `false` | For indexes, `true` enables five rotation updates and a positive integer chooses the count |
| `storeVectors` | `false` | For indexes, retain float32 rows for exact reranking |

## Residual IVF-PQ

```js
import { IndexIVFPQ } from 'faiss-typescript'

const index = new IndexIVFPQ(128, 128, 32, 6, { nprobe: 12 })
index.train(training).add(database)
const top = index.search(queries, 10, { nprobe: 20, maxCodes: 5000 })
```

An inverted file partitions rows by a coarse centroid. For each assigned vector `x` with centroid `c` the product quantizer encodes `x - c`. Inner product and cosine use spherical coarse clustering. Search chooses nearby lists and scores the residual codes. Squared L2 uses query residuals. See the [Faiss IVF-PQ reference](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexIVFPQ.html).

- `nprobe` defaults to 1. Increase toward `nlist` to search more lists. A per-query override applies to the current batch. Probing every list still uses compressed scores.
- `maxCodes` caps visited entries per query, including entries skipped by a filter. The default visits every entry of the selected lists.
- `listSizes` gives counts by list. `listIds` gives the list assignment for each stored row. `coarseCentroids` uses the same coordinate system as the codebooks.
- For repeated L2 searches call `precomputeTables()` after training. It caches `8 * nlist * M * 2 ** nbits` bytes in RAM to share the query dot products across lists. `precomputedTableBytes` reports the allocation. `clearPrecomputedTables()` releases it. When large terms nearly cancel, search recomputes the distance directly from the packed code before ranking. This also works with `storeVectors` off. Direct and cached scores can still differ slightly through rounding.
- With `storeVectors: true`, pass `{ rerank: 100 }` to rescore up to 100 candidates. Set the shortlist length to at least `k`. Reranking computes exact scores within the shortlist.

When the probed lists contain at most `rerank` rows or `maxCodes` is at most `rerank`, IVF-PQ scores the visited rows directly from the stored vectors. This decision is made per query, before filtering. The filter still runs once per visited ID in probe order. A smaller probe or code budget still limits which rows can be reranked.

For an exact reference over the entire index, set `rerank` to at least `ntotal`. For IVF-PQ, also set `nprobe` to `nlist` and omit `maxCodes`.

## Optimized product quantization

```js
import { OPQMatrix } from 'faiss-typescript'

const opq = new OPQMatrix(128, 32, 6, { opqIterations: 5 }).train(training)
const pq = opq.quantizer
const codes = pq.computeCodes(opq.apply(database))
const decoded = opq.reverseTransform(pq.decode(codes))
console.log(opq.trainingErrors)
```

[OPQ](https://faiss.ai/cpp_api/struct/structfaiss_1_1OPQMatrix.html) learns an orthogonal transform to reduce quantization error. Training compares the identity transform with a variance-balanced permutation. It alternates codebook updates with Givens rotations that improve the orthogonal Procrustes objective. For dimensions above 64 each update uses seeded, shuffled blocks of up to 64 axes. The best training solution is retained. `matrix` is row-major and `trainingErrors` tracks mean squared error per component.

Setting `opq` on an index handles transformation, encoding, search and inverse transformation together. IVF-PQ learns its transform from coarse residuals. The rotation costs `8 * d * d` bytes and a dense matrix-vector multiplication per projected row.

## Factory and snapshots

```js
import { indexFactory, serializeIndex, deserializeIndex } from 'faiss-typescript'

const index = indexFactory(128, 'OPQ32,IVF128,PQ32x6', 'l2')
index.train(training).add(database)
const bytes = serializeIndex(index)
const restored = deserializeIndex(bytes)
restored.add(nextBatch)
```

Supported descriptions include `Flat`, `HNSW16`, `HNSW16,Flat`, `PQ32`, `PQ32x6`, `IVF128,PQ32x6` and the `OPQ32,` prefix for PQ and IVF-PQ. Use the same block count in OPQ and PQ.

`serialize()` and `serializeIndex(index)` return a `Uint8Array` in the package-specific `FTS1` format. Native Faiss uses a separate index file format. The little-endian snapshot includes a version tag, CRC32, IDs, trained parameters, packed codes or vectors, and graph links and generator state for HNSW. Use snapshots from trusted sources. The checksum detects accidental damage. Deserialization copies data and rebuilds postings and cosine scales. Recreate the optional L2 cache after loading.

In Node, `writeFile(path, index.serialize())` and `deserializeIndex(await readFile(path))` work with `node:fs/promises`. A browser can store the same bytes in IndexedDB. Training and search execute synchronously. For interactive applications run larger jobs in a Web Worker or Node worker thread.

## Verification

Run `npm test` for seeded checks against independent full sorts, decoded vectors, graph invariants, filter behavior, append batches and snapshot round trips. `npm run test:randomized` adds 160 combinations of metric, dimension, bit width, append boundaries and filters. `npm run coverage` runs local coverage on a current Node release. `npm run test:package` installs an offline tarball in a temporary consumer and compiles the public types. `npm run test:browser` launches headless Chrome, builds indexes and reads Node snapshots. Set `CHROME` to choose a browser executable.

### Native Faiss comparison

Use an optional Python environment for the reference checks.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install faiss-cpu
PYTHON=.venv/bin/python npm run test:reference
```

The harness compares exact labels and scores for all three metrics, measures HNSW recall against native exact search, and checks packed PQ bytes and decoded rows at all eight bit widths. It transfers learned codebooks to native Faiss, then compares IVF assignments, residual codes, scores and labels with OPQ turned on and off. This isolates the encoding and search math from differences between training implementations. The local tests evaluate training through distortion, orthogonality and held-out recall.

### Benchmark

`npm run benchmark` uses 10,000 seeded 64-dimensional vectors and 100 independent queries. To use your own row-major float32 buffers, pass the base file, query file and dimension. Use a dimension divisible by four. The harness runs exact search to establish ground truth and interleaves five timed batch searches per index after a warmup. Recall@10 is the mean fraction of the exact top ten IDs recovered per query. Snapshot bytes include learned parameters amortized over all rows. Runtime workspaces, derived postings and capacity reserved for appends use additional memory.

One local run on Node 24.16.0 and an Intel Core i9-12900HK used the first 20,000 training rows and the first 200 test rows of the [ANN-Benchmarks SIFT dataset](https://ann-benchmarks.com/sift-128-euclidean.hdf5). Each row has 128 dimensions. This is a subset with its own exact neighbors. Query rates are single-threaded observations and vary with processor load.

| Index | Recall@10 | Snapshot bytes per row | Median queries/s |
| --- | ---: | ---: | ---: |
| Flat | 100.0% | 512.0 | 217 |
| PQ32x6 | 71.2% | 25.6 | 786 |
| OPQ32,PQ32x6 | 71.4% | 32.2 | 783 |
| IVF141,PQ32x6 | 70.3% | 33.3 | 2,269 |
| IVF141,PQ32x6 with 2.20 MiB L2 cache | 70.3% | 33.3 | 4,138 |
| IVF141,PQ32x6 with 100 candidates reranked | 96.6% | 545.3 | 2,031 |
| HNSW16 | 99.9% | 645.4 | 2,582 |

The run used squared L2, 4,096 training examples, eight Lloyd iterations, three OPQ updates, 12 probed IVF lists and HNSW search width 64. To reproduce the subset from a local copy of the HDF5 dataset, run the following with Python and h5py installed.

```sh
python3 - <<'PY'
import h5py
with h5py.File('sift-128-euclidean.hdf5', 'r') as data:
    data['train'][:20000].astype('float32').tofile('base.f32')
    data['test'][:200].astype('float32').tofile('queries.f32')
PY
npm run benchmark -- base.f32 queries.f32 128
```

### Tune on representative queries

Data distribution changes the operating point. The default seeded uniform benchmark illustrates the effect of search width. These runs used the same trained indexes and varied search options on 100 held-out queries.

| Index | Search settings | Recall@10 |
| --- | --- | ---: |
| HNSW16 | `efSearch: 64` | 85.2% |
| HNSW16 | `efSearch: 128` | 95.4% |
| HNSW16 | `efSearch: 256` | 99.0% |
| IVF100,PQ16x6 | `nprobe: 12, rerank: 100` | 48.6% |
| IVF100,PQ16x6 | `nprobe: 12, rerank: 500` | 48.7% |
| IVF100,PQ16x6 | `nprobe: 64, rerank: 100` | 91.2% |
| IVF100,PQ16x6 | `nprobe: 64, rerank: 500` | 96.1% |

Here, widening the set of IVF lists produced the largest gain. A larger shortlist then helped within those lists. Start with an exact top ten for a sample of real queries. Vary one option at a time and choose the smallest search budget that meets the recall target.

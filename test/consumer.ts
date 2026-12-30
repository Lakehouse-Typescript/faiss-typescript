import {
  Index,
  IndexFlat,
  IndexFlat64,
  IndexFlatIP,
  IndexFlatL2,
  IndexHNSWFlat,
  IndexIVFPQ,
  IndexPQ,
  OPQMatrix,
  ProductQuantizer,
  deserializeIndex,
  indexFactory,
  normalizeL2,
  serializeIndex,
  type Metric,
  type SearchResult,
  type VectorIndex,
  type Vectors,
} from 'faiss-typescript'

const x: Vectors = [
  [1, 0],
  [0, 1],
] as const
const metric: Metric = 'cosine'
const trained: Index[] = [
  new IndexFlat(2, metric),
  new IndexFlatL2(2),
  new IndexFlatIP(2),
  new IndexPQ(2, 1, 1),
  new IndexIVFPQ(2, 2, 1, 1, { nprobe: 2 }),
  new IndexHNSWFlat(2, 8, { efConstruction: 16 }),
  indexFactory(2, 'OPQ1,PQ1x1'),
]

for (const index of trained) {
  index.train(x).addWithIds(normalizeL2(x, 2), new Uint32Array([4, 5]))
  const result: SearchResult = index.search(x, 2)
  const loaded: VectorIndex = deserializeIndex(serializeIndex(index))
  loaded.searchInto(x, 2, result, { filter: (id) => id > 0 })
  if (loaded instanceof IndexIVFPQ) loaded.nprobe = 1
  if (loaded instanceof IndexHNSWFlat) loaded.efSearch = 2
}

const opq = new OPQMatrix(2, 1, 1).train(x)
const pq: ProductQuantizer = opq.quantizer
opq.reverseTransform(pq.decode(pq.computeCodes(opq.apply(x))))
// @ts-expect-error Unsupported metrics are rejected in callers.
new IndexFlat(2, 'euclidean')
// @ts-expect-error Scores and labels have dedicated buffers.
new IndexFlat(2).searchInto(x, 1, { labels: new Float64Array(2) })

const wide = new IndexFlat64(2).add(x, [-1n, 9007199254740993n])
const saved = IndexFlat64.deserialize(wide.serialize()).upsert([0, 0], [-1n])
const signed: BigInt64Array = saved.search(x, 2, { filter: (id) => id < 0n }).labels
void signed
// @ts-expect-error Signed index labels are bigint.
wide.add(x, [1, 2])

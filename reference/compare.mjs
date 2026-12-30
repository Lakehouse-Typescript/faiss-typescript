import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { IndexFlat, IndexFlat64, IndexHNSWFlat, IndexIVFPQ, ProductQuantizer } from 'faiss-typescript'
import { vectors } from '../scripts/data.mjs'

const d = 20,
  M = 5,
  k = 10
const train = vectors(720, d, 107),
  base = vectors(432, d, 82),
  query = vectors(18, d, 200)
const signedIds = Array.from({ length: base.length / d }, (_, i) =>
  i % 2 ? -(1n << 63n) + BigInt(i) : (1n << 63n) - 1n - BigInt(i),
)
signedIds.splice(0, 6, -1n, 0n, 9007199254740992n, 9007199254740993n, -(1n << 63n), (1n << 63n) - 1n)
const signedQueries = new Float32Array([...query, ...base.subarray(0, 6 * d)])
const data = { d, M, k, base, query, signedIds: signedIds.map(String), flat: [], pq: [], ivf: [] }
for (const metric of ['l2', 'ip', 'cosine']) {
  const flat = new IndexFlat(d, metric).add(base)
  const hnsw = new IndexHNSWFlat(d, 12, { metric, efSearch: 80 }).add(base)
  const index64 = new IndexFlat64(d, metric).add(base, signedIds)
  const signed = IndexFlat64.deserialize(index64.serialize()).search(signedQueries, k)
  data.flat.push({
    metric,
    ...flat.search(query, k),
    graph: hnsw.search(query, k).labels,
    signed: { labels: Array.from(signed.labels, String), distances: signed.distances, valid: signed.valid },
  })
}
for (let nbits = 1; nbits <= 8; nbits++) {
  const pq = new ProductQuantizer(d, M, nbits, { iterations: 5 }).train(train)
  const codes = pq.computeCodes(base)
  data.pq.push({ nbits, centroids: pq.centroids, codes, decoded: pq.decode(codes) })
}
for (const metric of ['l2', 'ip'])
  for (const opq of [false, 3]) {
    const index = new IndexIVFPQ(d, 12, M, 5, { metric, opq, nprobe: 5 }).train(train).add(base)
    data.ivf.push({
      metric,
      opq,
      rotation: index.rotationMatrix,
      centers: index.coarseCentroids,
      centroids: index.quantizer.centroids,
      codes: index.codes,
      lists: index.listIds,
      nlist: index.nlist,
      nbits: index.nbits,
      nprobe: index.nprobe,
      ...index.search(query, k),
    })
  }

const result = spawnSync(
  process.env.PYTHON ?? 'python3',
  [fileURLToPath(new URL('faiss_check.py', import.meta.url))],
  {
    input: JSON.stringify(data, (_, v) => (ArrayBuffer.isView(v) ? Array.from(v) : v)),
    stdio: ['pipe', 'inherit', 'inherit'],
  },
)
if (result.error) throw result.error
process.exitCode = result.status ?? 1

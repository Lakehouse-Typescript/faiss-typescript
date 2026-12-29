import { readFileSync } from 'node:fs'
import { cpus } from 'node:os'
import { IndexFlatL2, IndexHNSWFlat, IndexPQ, IndexIVFPQ } from 'faiss-typescript'
import { recall, vectors } from './data.mjs'

const [baseFile, queryFile, dimension] = process.argv.slice(2)
const d = Number(dimension ?? 64),
  k = 10
function read(file) {
  const bytes = readFileSync(file)
  if (bytes.byteLength % (4 * d)) throw new Error('Expected whole rows of float32 data')
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
}
const x = baseFile ? read(baseFile) : vectors(10000, d, 23)
const q = queryFile ? read(queryFile) : vectors(100, d, 71)
const n = x.length / d,
  nq = q.length / d
if (!Number.isInteger(d) || d % 4 || n < 64 || !nq)
  throw new Error('Use d divisible by 4, at least 64 vectors and one query')
const M = d / 4,
  nlist = Math.min(n, Math.round(Math.sqrt(n))),
  nprobe = Math.min(12, nlist)
const training = { maxTrainingPoints: Math.min(n, Math.max(4096, nlist)), iterations: 8 }
console.log(`${process.version}, ${cpus()[0].model}, single thread`)
console.log(
  `${n} vectors, ${nq} queries, d=${d}, k=${k}, L2, ${baseFile ? 'file input' : 'seeded uniform input'}`,
)
const jobs = []
function prepare(name, index, search = {}, cache = false) {
  const begin = performance.now()
  if (!index.isTrained) index.train(x)
  index.add(x)
  if (cache) index.precomputeTables()
  const build = (performance.now() - begin) / 1000
  jobs.push({ name, index, search, build, bytes: index.serialize().length / n, samples: [] })
}

prepare('Flat', new IndexFlatL2(d))
prepare(`PQ${M}x6`, new IndexPQ(d, M, 6, training))
prepare(`OPQ${M},PQ${M}x6`, new IndexPQ(d, M, 6, { ...training, opq: 3 }))
const ivf = `IVF${nlist},PQ${M}x6 p=${nprobe}`
prepare(ivf, new IndexIVFPQ(d, nlist, M, 6, { ...training, nprobe }))
prepare(ivf + ' cached', new IndexIVFPQ(d, nlist, M, 6, { ...training, nprobe }), {}, true)
prepare(ivf + ' rerank=100', new IndexIVFPQ(d, nlist, M, 6, { ...training, nprobe, storeVectors: true }), {
  rerank: 100,
})
prepare('HNSW16 efSearch=64', new IndexHNSWFlat(d, 16, { efSearch: 64 }))

// Interleave indexes to reduce the effect of changing machine load during long runs.
let truth
for (let round = 0; round <= 5; round++) {
  for (const job of jobs) {
    const start = performance.now()
    const result = job.index.search(q, k, job.search)
    const elapsed = performance.now() - start
    if (round === 0) {
      truth ??= result.labels
      job.quality = recall(result.labels, truth, k)
    } else {
      job.samples.push(elapsed)
    }
  }
}
console.log('Index'.padEnd(34), 'Build (s)  Snap B/row   Cache MiB   Recall@10   Median QPS')
for (const { name, build, bytes, quality, samples, index } of jobs) {
  const median = samples.sort((a, b) => a - b)[2]
  const cache = (index.precomputedTableBytes ?? 0) / 1048576
  const fields = [
    build.toFixed(3),
    bytes.toFixed(1),
    cache.toFixed(2),
    quality.toFixed(3),
    Math.round((nq * 1000) / median),
  ]
  console.log(name.padEnd(33), ...fields.map((value) => String(value).padStart(11)))
}

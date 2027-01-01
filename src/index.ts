import { type Index, readHeader } from './base.js'
import { Reader } from './binary.js'
import { IndexIVFPQ, IndexPQ } from './compressed.js'
import { IndexFlat, IndexFlatCosine, IndexFlatIP, IndexFlatL2 } from './flat.js'
import { IndexHNSWFlat } from './hnsw.js'
import { metricType, type Metric } from './math.js'

export { Index, type IndexKind, type SearchOptions, type SearchResult } from './base.js'
export { IndexFlat, IndexFlatL2, IndexFlatIP, IndexFlatCosine, type RangeSearchResult } from './flat.js'
export type { ArrowBatch, ArrowColumns, ArrowVector } from './arrow.js'
export { IndexFlat64, type SearchResult64, type SearchOptions64 } from './flat64.js'
export { IndexPQ, IndexIVFPQ, type PQOptions, type IVFPQOptions } from './compressed.js'
export { IndexHNSWFlat, type HNSWOptions } from './hnsw.js'
export { OPQMatrix, type OPQOptions } from './opq.js'
export { ProductQuantizer } from './pq.js'
export { type TrainingOptions } from './kmeans.js'
export { normalizeL2, type Ids, type Metric, type Vector, type Vectors } from './math.js'

export type VectorIndex = IndexFlat | IndexPQ | IndexIVFPQ | IndexHNSWFlat

/** Parse Flat, HNSW16, PQ8x4, IVF64,PQ8, and OPQ8,IVF64,PQ8 descriptions. */
export function indexFactory(d: number, description: string, metric: Metric = 'l2'): VectorIndex {
  metricType(metric)
  const key = description.trim()
  if (key === 'Flat')
    return metric === 'l2'
      ? new IndexFlatL2(d)
      : metric === 'ip'
        ? new IndexFlatIP(d)
        : new IndexFlatCosine(d)
  const graph = /^HNSW(\d+)(?:,Flat)?$/.exec(key)
  if (graph) return new IndexHNSWFlat(d, Number(graph[1]), { metric })
  const pq = /^(?:OPQ(\d+),)?(?:IVF(\d+),)?PQ(\d+)(?:x(\d+))?$/.exec(key)
  if (!pq) throw new RangeError(`Unsupported index description "${description}"`)
  const M = Number(pq[3]),
    bits = Number(pq[4] ?? 8),
    opq = pq[1] !== undefined
  if (opq && Number(pq[1]) !== M) throw new RangeError('OPQ and PQ must have the same M')
  return pq[2] === undefined
    ? new IndexPQ(d, M, bits, { metric, opq })
    : new IndexIVFPQ(d, Number(pq[2]), M, bits, { metric, opq })
}

/** Encode the index in the portable, versioned faiss-typescript snapshot format. */
export function serializeIndex(index: Index): Uint8Array {
  return index.serialize()
}

export function deserializeIndex(bytes: Uint8Array): VectorIndex {
  const reader = new Reader(bytes)
  const header = readHeader(reader)
  let index: VectorIndex
  switch (header.kind) {
    case 'Flat':
      index = IndexFlat.read(reader, header)
      break
    case 'HNSW':
      index = IndexHNSWFlat.read(reader, header)
      break
    case 'PQ':
    case 'IVFPQ':
      index = IndexPQ.read(reader, header)
      break
  }
  reader.end()
  index.restoreIds(header)
  return index
}

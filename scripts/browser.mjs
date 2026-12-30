import { once } from 'node:events'
import { createServer } from 'node:http'
import { execFile } from 'node:child_process'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { IndexHNSWFlat, IndexIVFPQ } from 'faiss-typescript'
import { vectors } from './data.mjs'

const x = vectors(160, 8),
  q = vectors(3, 8, 27)
const cases = [
  new IndexHNSWFlat(8, 8, { metric: 'cosine' }).add(x),
  new IndexIVFPQ(8, 5, 4, 4, { opq: 2, nprobe: 3 }).train(x).add(x),
].map((index) => ({ bytes: [...index.serialize()], labels: [...index.search(q, 5).labels] }))
const html = `<!doctype html><meta charset="utf-8"><body>
<script type="module">
try {
  const {indexFactory,deserializeIndex,IndexFlat64}=await import('/dist/index.js')
  const x=new Float32Array(${JSON.stringify([...x])}),q=new Float32Array(${JSON.stringify([...q])})
  for (const {bytes,labels} of ${JSON.stringify(cases)}) {
    const index=deserializeIndex(new Uint8Array(bytes))
    if (!index.search(q,5).labels.every((id,i)=>id===labels[i])) throw Error('Snapshot mismatch')
  }
  for(const key of ['Flat','HNSW8','PQ4x4','OPQ4,IVF5,PQ4x4']) {
    const index=indexFactory(8,key).train(x).add(x)
    const first=index.search(q,3)
    const second=deserializeIndex(index.serialize()).search(q,3)
    if (first.labels.some((id,i)=>id<0 || id!==second.labels[i] || !Number.isFinite(first.distances[i]))) throw Error(key)
  }
  const index=new IndexFlat64(2).add([[2,3],[2,3]], [9007199254740993n,-1n])
  const hits=IndexFlat64.deserialize(index.serialize()).search([2,3],3)
  if (hits.labels[0]!==-1n || hits.labels[1]!==9007199254740993n || hits.valid.join()!=='1,1,0')
    throw Error('Signed label or padding mismatch')
  document.body.dataset.result='passed'
} catch(error) {
  document.body.textContent=error.stack??String(error)
}
</script>`
const server = createServer(async (req, res) => {
  if (req.url === '/') {
    res.writeHead(200, { 'content-type': 'text/html' }).end(html)
    return
  }
  if (/^\/dist\/[a-z0-9]+\.js$/.test(req.url)) {
    try {
      const src = await readFile(new URL('..' + req.url, import.meta.url))
      res.writeHead(200, { 'content-type': 'text/javascript' }).end(src)
      return
    } catch {}
  }
  res.writeHead(404).end()
})
const profile = await mkdtemp(join(tmpdir(), 'faiss-web-'))
try {
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const { stdout } = await promisify(execFile)(
    process.env.CHROME ?? 'google-chrome',
    [
      '--headless',
      '--disable-gpu',
      '--no-first-run',
      '--disable-background-networking',
      '--disable-default-apps',
      '--user-data-dir=' + profile,
      '--dump-dom',
      '--virtual-time-budget=15000',
      'http://127.0.0.1:' + server.address().port + '/',
    ],
    { timeout: 60000 },
  )
  if (!stdout.includes('data-result="passed"')) throw new Error(stdout.slice(0, 1500))
  console.log('Browser search, training and Node snapshot exchange passed')
} finally {
  server.close()
  server.closeAllConnections()
  await rm(profile, { recursive: true, force: true, maxRetries: 5 })
}

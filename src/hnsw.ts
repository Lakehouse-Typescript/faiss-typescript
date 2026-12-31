import { Index, type Header, type SearchOptions, type SearchResult } from './base.js'
import { check, type Reader, type Writer } from './binary.js'
import { searchFlat } from './flat.js'
import { Heap } from './heap.js'
import { clampCosine, cost, grow, integer, Random, type Metric } from './math.js'

export interface HNSWOptions {
  metric?: Metric
  seed?: number
  efConstruction?: number
  efSearch?: number
}

class Beam {
  readonly candidates: Heap
  readonly best: Heap
  constructor(width: number) {
    this.candidates = new Heap(width)
    this.best = new Heap(width)
  }
}

export class IndexHNSWFlat extends Index {
  readonly seed: number
  readonly efConstruction: number
  private width = 64
  private readonly rng: Random
  private entry = -1
  private data: Float32Array = new Float32Array(0)
  private levels: Uint8Array = new Uint8Array(0)
  private offsets: Uint32Array = new Uint32Array(1)
  private links: Int32Array = new Int32Array(0)
  private visited: Uint32Array = new Uint32Array(0)
  private epoch = 0

  constructor(
    d: number,
    readonly M = 16,
    options: HNSWOptions = {},
  ) {
    super(d, options.metric ?? 'l2', 'HNSW')
    integer(M, 'M', 2, 512)
    this.efConstruction = integer(options.efConstruction ?? Math.max(M, 100), 'efConstruction', M)
    this.efSearch = options.efSearch ?? 64
    this.seed = options.seed ?? 1234
    this.rng = new Random(this.seed)
  }

  get efSearch(): number {
    return this.width
  }
  set efSearch(value: number) {
    this.width = integer(value, 'efSearch')
  }
  get maxLevel(): number {
    return this.entry < 0 ? -1 : this.levels[this.entry]
  }
  levelOf(id: number): number {
    return this.levels[this.row(id)]
  }

  /** Inspect the external labels adjacent to a node at a given graph level. */
  neighbors(id: number, level = 0): Float64Array {
    const row = this.row(id)
    integer(level, 'level', 0, this.levels[row])
    const start = this.start(row, level),
      end = start + this.capacity(level)
    const ids: number[] = []
    for (let i = start; i < end && this.links[i] >= 0; i++) ids.push(this.label(this.links[i]))
    return Float64Array.from(ids)
  }

  reconstruct(id: number): Float32Array {
    const i = this.row(id) * this.d
    return this.data.slice(i, i + this.d)
  }

  protected clearRows() {
    this.entry = -1
    this.epoch = 0
    this.data = new Float32Array(0)
    this.levels = new Uint8Array(0)
    this.offsets = new Uint32Array(1)
    this.links = new Int32Array(0)
    this.visited = new Uint32Array(0)
    this.rng.state = this.seed
  }

  private capacity(level: number): number {
    return level ? this.M : 2 * this.M
  }
  private start(row: number, level: number): number {
    return this.offsets[row] + (level ? (level + 1) * this.M : 0)
  }

  private descend(x: Float32Array, q: number, stop: number): number {
    const { data, d, links, ip, M } = this
    let row = this.entry
    let score = cost(ip, x, q, data, row * d, d)
    for (let level = this.maxLevel; level > stop; level--) {
      let previous: number
      do {
        previous = row
        const start = this.start(row, level)
        for (let i = start; i < start + M; i++) {
          const next = links[i]
          if (next < 0) break
          const value = cost(ip, x, q, data, next * d, d)
          if (value < score) {
            score = value
            row = next
          }
        }
      } while (row !== previous)
    }
    return row
  }

  private layer(
    x: Float32Array,
    q: number,
    entry: number,
    level: number,
    beam: Beam,
    options?: SearchOptions,
  ) {
    const filter = options?.filter
    const { data, d, links, visited, ip } = this
    // Keep graph construction on raw costs. Query pruning and ranking must agree.
    const cosine = options !== undefined && this.metric === 'cosine'
    const { best, candidates } = beam
    candidates.size = best.size = 0
    if (++this.epoch > 0xffffffff) {
      visited.fill(0)
      this.epoch = 1
    }
    const epoch = this.epoch
    const raw = cost(ip, x, q, data, entry * d, d)
    const score = cosine ? clampCosine(raw) : raw
    visited[entry] = epoch
    candidates.push(-score, entry)
    const first = options ? this.label(entry) : entry
    if (!filter || filter(first)) best.push(score, first)
    const capacity = this.capacity(level)
    while (candidates.size) {
      if (-candidates.keys[0] > best.bound) break
      const row = candidates.pop()
      const start = this.start(row, level)
      for (let i = start; i < start + capacity; i++) {
        const neighbor = links[i]
        if (neighbor < 0) break
        if (visited[neighbor] === epoch) continue
        visited[neighbor] = epoch
        const distance = cost(ip, x, q, data, neighbor * d, d)
        const value = cosine ? clampCosine(distance) : distance
        if (value > best.bound) continue
        // Rejected nodes can still bridge two eligible neighborhoods.
        const id = options ? this.label(neighbor) : neighbor
        if ((filter && !filter(id)) || best.offer(value, id)) candidates.push(-value, neighbor)
      }
    }
  }

  /** Diversify directions first. Fill remaining capacity from the nearest skipped nodes. */
  private select(heap: Heap, chosen: Int32Array, limit: number, owner: number, level: number) {
    const n = heap.sort()
    const { data, d, ip } = this
    let count = 0
    // Reserve adjacent insertion links on the base layer. This keeps duplicates
    // and disconnected clusters reachable even after reciprocal edge pruning.
    if (!level) {
      for (let i = 0; i < n; i++) {
        if (Math.abs(heap.ids[i] - owner) === 1) {
          chosen[count++] = heap.ids[i]
          heap.ids[i] = -1
        }
      }
    }
    for (let i = 0; i < n && count < limit; i++) {
      const candidate = heap.ids[i]
      if (candidate < 0) continue
      let diverse = true
      for (let j = 0; j < count; j++) {
        if (cost(ip, data, candidate * d, data, chosen[j] * d, d) < heap.keys[i]) {
          diverse = false
          break
        }
      }
      if (diverse) {
        chosen[count++] = candidate
        heap.ids[i] = -1
      }
    }
    for (let i = 0; i < n && count < limit; i++) {
      if (heap.ids[i] >= 0) chosen[count++] = heap.ids[i]
    }
    return count
  }

  private reciprocal(owner: number, row: number, level: number, prune: Heap, selected: Int32Array) {
    const { links, data, d, ip } = this
    const start = this.start(owner, level),
      capacity = this.capacity(level)
    for (let i = start; i < start + capacity; i++) {
      if (links[i] < 0) {
        links[i] = row
        return
      }
    }
    for (let i = start; i < start + capacity; i++) {
      const candidate = links[i]
      prune.push(cost(ip, data, owner * d, data, candidate * d, d), candidate)
    }
    prune.push(cost(ip, data, owner * d, data, row * d, d), row)
    this.select(prune, selected, capacity, owner, level)
    links.set(selected.subarray(0, capacity), start)
  }

  protected addRows(x: Float32Array) {
    const { ntotal, d, M } = this
    const end = ntotal + x.length / d
    this.data = grow(this.data, end * d)
    this.data.set(x, ntotal * d)
    this.levels = grow(this.levels, end)
    this.visited = grow(this.visited, end)
    this.offsets = grow(this.offsets, end + 1)
    for (let row = ntotal; row < end; row++) {
      const level = Math.floor(-Math.log(1 - this.rng.next()) / Math.log(M))
      this.levels[row] = level
      this.offsets[row + 1] = integer(this.offsets[row] + (2 + level) * M, 'graph size', 1, 0xffffffff)
    }
    this.links = grow(this.links, this.offsets[end])
    this.links.fill(-1, this.offsets[ntotal], this.offsets[end])
    const beam = new Beam(Math.min(end, this.efConstruction))
    const prune = new Heap(2 * M + 1)
    const chosen = new Int32Array(M + 1),
      selected = new Int32Array(2 * M)
    for (let row = ntotal; row < end; row++) {
      const level = this.levels[row]
      if (this.entry < 0) {
        this.entry = row
        continue
      }
      let ep = this.descend(this.data, row * d, level)
      for (let layer = Math.min(level, this.maxLevel); layer >= 0; layer--) {
        this.layer(this.data, row * d, ep, layer, beam)
        let n = this.select(beam.best, chosen, M, row, layer)
        // The first sorted row becomes the entry for the denser layer below.
        ep = chosen[0]
        if (!layer && !chosen.subarray(0, n).includes(row - 1)) chosen[n++] = row - 1
        this.links.set(chosen.subarray(0, n), this.start(row, layer))
        for (let j = 0; j < n; j++) this.reciprocal(chosen[j], row, layer, prune, selected)
      }
      if (level > this.maxLevel) this.entry = row
    }
  }

  protected searchRows(x: Float32Array, k: number, out: SearchResult, options: SearchOptions) {
    const ef = integer(options.efSearch ?? this.width, 'efSearch')
    if (!this.ntotal || !x.length) return
    const width = Math.max(k, ef)
    // A full beam visits every row. Keep graph order when a filter observes visits.
    if (width >= this.ntotal && !options.filter) {
      return searchFlat(this, this.data, x, k, out, (row) => this.label(row))
    }
    const beam = new Beam(Math.min(this.ntotal, width))
    const result = new Heap(Math.min(k, this.ntotal))
    for (let i = 0, o = 0; i < x.length; i += this.d, o += k) {
      const ep = this.descend(x, i, 0)
      this.layer(x, i, ep, 0, beam, options)
      for (let j = 0; j < beam.best.size; j++) result.offer(beam.best.keys[j], beam.best.ids[j])
      result.write(out.labels, out.distances, o, this.ip)
    }
  }

  protected writeData(writer: Writer) {
    const n = this.ntotal
    writer.u32(this.M, this.efConstruction, this.width, this.seed, this.rng.state, this.entry + 1)
    writer.array(this.data.subarray(0, n * this.d))
    writer.array(this.levels.subarray(0, n))
    writer.array(this.links.subarray(0, this.offsets[n]))
  }

  /** @internal */
  static read(reader: Reader, { d, count, metric }: Header): IndexHNSWFlat {
    const M = reader.u32()
    const index = new IndexHNSWFlat(d, M, {
      metric,
      efConstruction: reader.u32(),
      efSearch: reader.u32(),
      seed: reader.u32(),
    })
    index.rng.state = reader.u32()
    index.entry = reader.u32() - 1
    check(count ? index.entry >= 0 && index.entry < count : index.entry === -1)
    index.data = reader.array(Float32Array, d * count)
    index.levels = reader.array(Uint8Array, count)
    index.offsets = new Uint32Array(count + 1)
    for (let row = 0; row < count; row++) {
      const level = index.levels[row]
      check(level <= 32 && level <= index.maxLevel)
      const offset = index.offsets[row] + (level + 2) * M
      check(offset <= 0xffffffff)
      index.offsets[row + 1] = offset
    }
    index.links = reader.array(Int32Array, index.offsets[count])
    index.visited = new Uint32Array(count)
    for (let row = 0; row < count; row++) {
      for (let level = 0; level <= index.levels[row]; level++) {
        const start = index.start(row, level)
        let padding = false
        for (let j = start; j < start + index.capacity(level); j++) {
          const neighbor = index.links[j]
          if (neighbor === -1) padding = true
          else {
            check(
              !padding &&
                neighbor >= 0 &&
                neighbor < count &&
                neighbor !== row &&
                index.levels[neighbor] >= level,
            )
            check(index.visited[neighbor] !== start + 1)
            index.visited[neighbor] = start + 1
          }
        }
      }
    }
    index.visited.fill(0)
    return index
  }
}

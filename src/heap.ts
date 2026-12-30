import { grow } from './math.js'

/** Max heap ordered by (cost, label). Negated costs give HNSW a minimum frontier. */
export class Heap {
  size = 0
  keys: Float64Array
  ids: Float64Array

  constructor(
    readonly limit: number,
    private readonly labels?: BigInt64Array,
  ) {
    this.keys = new Float64Array(limit)
    this.ids = new Float64Array(limit)
  }

  // Dense rows stay in the heap. Read external 64-bit labels only to break ties.
  private less(a: number, b: number) {
    return this.labels ? this.labels[a] < this.labels[b] : a < b
  }

  get bound(): number {
    return this.size < this.limit ? Infinity : this.keys[0]
  }

  offer(key: number, id: number): boolean {
    if (this.size < this.limit) {
      this.push(key, id)
      return true
    }
    if (key > this.keys[0] || (key === this.keys[0] && !this.less(id, this.ids[0]))) return false
    this.sink(key, id)
    return true
  }

  push(key: number, id: number) {
    let i = this.size++
    if (i === this.keys.length) {
      this.keys = grow(this.keys, i + 1)
      this.ids = grow(this.ids, i + 1)
    }
    const { keys, ids } = this
    while (i > 0) {
      const p = (i - 1) >>> 1
      if (keys[p] > key || (keys[p] === key && !this.less(ids[p], id))) break
      keys[i] = keys[p]
      ids[i] = ids[p]
      i = p
    }
    keys[i] = key
    ids[i] = id
  }

  private sink(key: number, id: number) {
    const { keys, ids, size } = this
    let i = 0
    while (2 * i + 1 < size) {
      let j = 2 * i + 1
      if (
        j + 1 < size &&
        (keys[j + 1] > keys[j] || (keys[j + 1] === keys[j] && this.less(ids[j], ids[j + 1])))
      )
        j++
      if (keys[j] < key || (keys[j] === key && !this.less(id, ids[j]))) break
      keys[i] = keys[j]
      ids[i] = ids[j]
      i = j
    }
    keys[i] = key
    ids[i] = id
  }

  pop(): number {
    const id = this.ids[0]
    this.size--
    if (this.size) this.sink(this.keys[this.size], this.ids[this.size])
    return id
  }

  /** Drain into the same storage. The next search reuses the empty heap. */
  sort(): number {
    const n = this.size
    while (this.size > 0) {
      const key = this.keys[0],
        id = this.pop()
      this.keys[this.size] = key
      this.ids[this.size] = id
    }
    return n
  }

  write(labels: Float64Array, distances: Float64Array, start: number, ip: boolean) {
    while (this.size) {
      const i = start + this.size - 1
      distances[i] = ip ? -this.keys[0] : this.keys[0]
      labels[i] = this.pop()
    }
  }
}

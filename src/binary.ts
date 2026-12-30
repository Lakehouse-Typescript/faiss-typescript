import { finite } from './math.js'

const MAGIC = 0x31535446 // FTS1, little-endian
const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1
type Data = Uint8Array | Uint32Array | Int32Array | Float32Array | Float64Array | BigInt64Array

const crcTable = Uint32Array.from({ length: 256 }, (_, i) => {
  let c = i
  for (let b = 0; b < 8; b++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0)
  return c
})

function checksum(data: Uint8Array): number {
  let c = 0xffffffff
  for (let i = 8; i < data.length; i++) c = (c >>> 8) ^ crcTable[(c ^ data[i]) & 255]
  return (c ^ 0xffffffff) >>> 0
}

function swap(bytes: Uint8Array, width: number) {
  for (let i = 0; i < bytes.length; i += width) bytes.subarray(i, i + width).reverse()
}

export class Writer {
  private readonly parts: Data[] = []
  private length = 8

  u32(...values: number[]) {
    this.array(new Uint32Array(values))
  }

  array(data: Data) {
    this.parts.push(data)
    this.length += data.byteLength
  }

  finish(): Uint8Array {
    const data = new Uint8Array(this.length)
    const view = new DataView(data.buffer)
    view.setUint32(0, MAGIC, true)
    let pos = 8
    for (const part of this.parts) {
      data.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), pos)
      if (!LITTLE_ENDIAN && part.BYTES_PER_ELEMENT > 1)
        swap(data.subarray(pos, pos + part.byteLength), part.BYTES_PER_ELEMENT)
      pos += part.byteLength
    }
    view.setUint32(4, checksum(data), true)
    return data
  }
}

export function check(ok: unknown): asserts ok {
  if (!ok) throw new RangeError('Invalid index snapshot')
}

export class Reader {
  private pos = 8
  private readonly view: DataView

  constructor(private readonly data: Uint8Array) {
    check(data instanceof Uint8Array && data.byteLength >= 8)
    this.view = new DataView(data.buffer, data.byteOffset, data.byteLength)
    check(this.view.getUint32(0, true) === MAGIC && this.view.getUint32(4, true) === checksum(data))
  }

  u32(): number {
    check(this.pos + 4 <= this.data.byteLength)
    const value = this.view.getUint32(this.pos, true)
    this.pos += 4
    return value
  }

  flag(): boolean {
    const flag = this.u32()
    check(flag <= 1)
    return !!flag
  }

  array<T extends Data>(type: { new (count: number): T; BYTES_PER_ELEMENT: number }, count: number): T {
    const bytes = count * type.BYTES_PER_ELEMENT
    check(Number.isSafeInteger(bytes) && count >= 0 && bytes <= this.data.byteLength - this.pos)
    const result = new type(count)
    const dest = new Uint8Array(result.buffer)
    dest.set(this.data.subarray(this.pos, this.pos + bytes))
    if (!LITTLE_ENDIAN && type.BYTES_PER_ELEMENT > 1) swap(dest, type.BYTES_PER_ELEMENT)
    this.pos += bytes
    if (result instanceof Float32Array || result instanceof Float64Array) finite(result)
    return result
  }

  end() {
    check(this.pos === this.data.byteLength)
  }
}

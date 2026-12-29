import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtemp, rm, copyFile, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const temp = await mkdtemp(join(tmpdir(), 'faiss-consumer-'))
const run = (cmd, args, cwd = temp) => execFileSync(cmd, args, { cwd, encoding: 'utf8', timeout: 90000 })
try {
  const [result] = JSON.parse(
    run('npm', ['pack', '--json', '--ignore-scripts', '--pack-destination', temp], process.cwd()),
  )
  const paths = result.files.map((f) => f.path)
  for (const file of [
    'dist/index.js',
    'dist/index.d.ts',
    'README.md',
    'GUIDE.md',
    'LICENSE',
    'NOTICE',
    'examples/search.mjs',
  ]) {
    assert.ok(paths.includes(file), file)
  }
  assert.ok(paths.every((path) => !path.startsWith('test/') && !path.startsWith('src/')))
  await writeFile(join(temp, 'package.json'), JSON.stringify({ private: true, type: 'module' }))
  run('npm', ['install', '--ignore-scripts', '--offline', '--no-audit', '--no-fund', './' + result.filename])
  await copyFile('test/consumer.ts', join(temp, 'consumer.ts'))
  await copyFile('examples/search.mjs', join(temp, 'search.mjs'))
  await writeFile(
    join(temp, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: {
        strict: true,
        target: 'ES2022',
        module: 'NodeNext',
        lib: ['ES2022'],
        types: [],
        noEmit: true,
      },
      files: ['consumer.ts'],
    }),
  )
  run(resolve('node_modules/.bin/tsc'), ['-p', 'tsconfig.json'])
  const output = run(process.execPath, ['search.mjs'])
  assert.match(output, /Sketchbook 0\.995/)
  assert.match(output, /IVF-PQ top three/)
  console.log('Offline tarball installation, consumer types and example passed')
} finally {
  await rm(temp, { recursive: true, force: true })
}

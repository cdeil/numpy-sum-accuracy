// Runs numpy_bench.py in Pyodide, in Node.js.
//   node pyodide_bench.mjs <work folder> <seconds> [NumPy wheel]
// The work folder holds node/node_modules and wasm/bench-simd.mjs, see run.sh.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import path from 'node:path'
import process from 'node:process'

const [work, seconds, wheel] = process.argv.slice(2)
const load = (name) => import(pathToFileURL(path.resolve(work, name)).href)

// The arrays of kernel_bench.cpp with 1e6 values, as files.
const folder = path.resolve(work, 'data')
mkdirSync(folder, { recursive: true })
const bench = await (await load('wasm/bench-simd.mjs')).default()
for (const [kind, name] of ['likelihood', 'mixed', 'illcond', 'extreme'].entries()) {
  const start = bench._shared_data(kind, 1e6) / 8
  writeFileSync(path.join(folder, name + '.f64'), bench.HEAPF64.slice(start, start + 1e6))
}

const { loadPyodide } = await load('node/node_modules/pyodide/pyodide.mjs')
const pyodide = await loadPyodide({ packageCacheDir: path.resolve(work, 'node') })
const quiet = { messageCallback: () => {} }
await pyodide.loadPackage(wheel ? pathToFileURL(path.resolve(wheel)).href : 'numpy', quiet)
pyodide.mountNodeFS('/data', folder)
pyodide.setStdout({ batched: (line) => console.log(line) })
const script = readFileSync(new URL('./numpy_bench.py', import.meta.url), 'utf8')
pyodide.FS.writeFile('/numpy_bench.py', script)
pyodide.runPython(`
import sys
sys.argv = ["numpy_bench.py", "/data", "${Number(seconds)}"]
import runpy
runpy.run_path("/numpy_bench.py", run_name="__main__")
`)

// Runs the tests of np.precise_sum inside Pyodide, in Node.js.
//   node pyodide_test.mjs <work folder> <NumPy wheel>
import { pathToFileURL } from 'node:url'
import path from 'node:path'
import process from 'node:process'

const [work, wheel] = process.argv.slice(2)
const { loadPyodide } = await import(pathToFileURL(path.resolve(work, 'node/node_modules/pyodide/pyodide.mjs')).href)
const pyodide = await loadPyodide({ packageCacheDir: path.resolve(work, 'node') })
const quiet = { messageCallback: () => {} }
await pyodide.loadPackage(pathToFileURL(path.resolve(wheel)).href, quiet)
await pyodide.loadPackage('pytest', quiet)
pyodide.setStdout({ batched: (line) => console.log(line) })
process.exitCode = pyodide.runPython(`
import pytest
int(pytest.main(["-q", "-p", "no:cacheprovider", "--pyargs", "numpy._core.tests.test_precise_sum"]))
`)

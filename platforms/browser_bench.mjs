// Runs wasm_bench.mjs in a real browser engine, without a window.
//   node browser_bench.mjs <chromium|firefox|webkit> <folder with bench-*.mjs>
//        <module> <label> <seconds> <largest n>
// Needs playwright-core and its browsers: see run.sh.
import { createServer } from 'node:http'
import { createRequire } from 'node:module'
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import process from 'node:process'

const [engine, folder, file, label, seconds, largest] = process.argv.slice(2)
const playwright = createRequire(path.resolve(folder, '../node/index.js'))('playwright-core')
const here = path.dirname(fileURLToPath(import.meta.url))

// Cross-origin isolation gives the page the finest clock that the engine has.
const server = createServer(async (request, response) => {
  response.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
  response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp')
  const name = path.basename(new URL(request.url, 'http://x').pathname)
  try {
    const body = name === '' ? '<!doctype html><title>bench</title>'
      : await readFile(path.join(name === 'wasm_bench.mjs' ? here : folder, name))
    response.setHeader('Content-Type', name === '' ? 'text/html' : 'text/javascript')
    response.end(body)
  } catch {
    response.statusCode = 404
    response.end()
  }
}).listen(0, '127.0.0.1')
await new Promise((resolve) => server.once('listening', resolve))

const browser = await playwright[engine].launch()
try {
  const page = await browser.newPage()
  page.setDefaultTimeout(180000)
  await page.goto(`http://127.0.0.1:${server.address().port}/`)
  const { lines, clock, isolated } = await page.evaluate(async ([file, label, seconds, largest]) => {
    // The step of the clock, in ms.
    let clock = Infinity
    for (let i = 0; i < 50; i++) {
      const start = performance.now()
      let now = start
      while (now === start) now = performance.now()
      clock = Math.min(clock, now - start)
    }
    const { bench } = await import('./wasm_bench.mjs')
    const { default: createModule } = await import('./' + file)
    const lines = []
    // Samples of 50 clock steps: 2 % accuracy.
    const sampleUs = Math.max(200, 50 * 1000 * clock)
    await bench(createModule, { label, seconds, largest, sampleUs, print: (line) => lines.push(line) })
    return { lines, clock, isolated: crossOriginIsolated }
  }, [file, label, Number(seconds), Number(largest)])
  console.log(JSON.stringify({ kind: 'browser', platform: label, engine, version: browser.version(), clock_ms: clock, isolated }))
  for (const line of lines) console.log(line)
} finally {
  await browser.close()
  server.close()
}

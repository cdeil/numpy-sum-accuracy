// Runs the WebAssembly module and, on the same data in the same engine, a plain
// JavaScript loop and Math.sumPrecise. Works in Node.js, Bun, Deno and browsers.
// Output: the JSON lines of kernel_bench.cpp, through `print`.
const DATA = ['likelihood', 'mixed', 'illcond', 'extreme', 'cancel']

function loop(x) {
  let sum = 0
  for (let i = 0; i < x.length; i++) sum += x[i]
  return sum
}

function hex(value) {
  const view = new DataView(new ArrayBuffer(8))
  view.setFloat64(0, value)
  return view.getBigUint64(0).toString(16).padStart(16, '0')
}

// FNV-1a on 64-bit words, as in kernel_bench.cpp.
function hash(x) {
  const words = new BigUint64Array(x.buffer, x.byteOffset, x.length)
  let h = 0xcbf29ce484222325n
  for (const word of words) h = BigInt.asUintN(64, (h ^ word) * 0x100000001b3n)
  return h.toString(16).padStart(16, '0')
}

let sink = 0
function measure(n, call, seconds, sampleUs) {
  const sample = (repeats) => {
    const start = performance.now()
    for (let i = 0; i < repeats; i++) sink += call()
    return performance.now() - start
  }
  const stop = performance.now() + 1000 * seconds
  let repeats = 1
  while (sample(repeats) < sampleUs / 1000) repeats *= 2
  let best = Infinity
  for (let i = 0; i < 5 || performance.now() < stop; i++) best = Math.min(best, sample(repeats) / repeats)
  return (1e6 * best) / n
}

export async function bench(createModule, { label, seconds = 0.15, largest = 1e6, sampleUs = 200, js = true, print }) {
  const module = await createModule({ print })
  module.ccall('bench', 'number', ['string', 'number', 'number', 'number'], [label, seconds, largest, sampleUs])
  if (!js) return
  const cases = [['js_loop', loop]]
  if (typeof Math.sumPrecise === 'function') cases.push(['js_sumPrecise', (x) => Math.sumPrecise(x)])
  const jobs = [[4, 40000]]
  for (let n = 1000; n <= largest; n *= 10) jobs.push([0, n], [1, n], [2, n], [3, n])
  for (const [kind, n] of jobs) {
    const start = module._shared_data(kind, n) / 8
    const x = module.HEAPF64.slice(start, start + n)
    const input = hash(x)
    for (const [name, call] of cases) {
      const result = call(x)
      const line = {
        kind: 'sum', platform: label, case: name, data: DATA[kind], n, input, bits: hex(result),
        error_ulp: module._shared_error_ulp(result),
      }
      // Math.sumPrecise needs about 1 s for 1e7 numbers in some engines.
      if (kind === 0) line.ns = measure(n, () => call(x), seconds, sampleUs)
      print(JSON.stringify(line))
    }
  }
}

// Command line: wasm_bench.mjs <module.mjs> <label> <seconds> <largest n>
const argv = globalThis.process?.argv ?? []
if (argv[1]?.endsWith('wasm_bench.mjs')) {
  const { pathToFileURL } = await import('node:url')
  const { default: createModule } = await import(pathToFileURL(argv[2]).href)
  await bench(createModule, {
    label: argv[3], seconds: Number(argv[4] ?? 0.15), largest: Number(argv[5] ?? 1e7),
    print: (line) => console.log(line),
  })
}

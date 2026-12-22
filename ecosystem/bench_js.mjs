// JavaScript: a plain loop and Math.sumPrecise. Runs in Node.js, Bun and Deno.
// Called as: bench_js.mjs <data folder> <seconds per measurement>
import { readFileSync } from "node:fs";
import process from "node:process";

const DATA = ["nll", "mixed", "illcond"];
const PROBES = [ // see common.py
  [2 ** 53, 1, 1],
  [1, 1e100, 1, -1e100],
  [1e100, 1e50, 1, -1e50, -1e100],
];
const [folder, seconds] = [process.argv[2], Number(process.argv[3] ?? 0.1)];

let ecosystem = "Node.js (V8)";
let version = `${process.versions.node}, V8 ${process.versions.v8}`;
if (globalThis.Bun) {
  ecosystem = "Bun (JavaScriptCore)";
  version = Bun.version;
} else if (globalThis.Deno) {
  ecosystem = "Deno (V8)";
  version = `${Deno.version.deno}, V8 ${Deno.version.v8}`;
}

function loop(x) {
  let total = 0;
  for (let i = 0; i < x.length; i++) total += x[i];
  return total;
}

// The result as the 16 hex digits of the big-endian float64.
function bits(value) {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  return view.getBigUint64(0).toString(16).padStart(16, "0");
}

function measure(call) {
  // warm-up, so that the loop is compiled
  const ready = performance.now() + 500 * seconds;
  for (let i = 0; i < 20 && (i < 2 || performance.now() < ready); i++) call();
  const result = call();
  const times = [];
  const stop = performance.now() + 1000 * seconds;
  while (times.length < 3 || performance.now() < stop) {
    const start = process.hrtime.bigint();
    globalThis.sink = call(); // keep the result, so that the call is not removed
    times.push(Number(process.hrtime.bigint() - start) / 1e6);
  }
  times.sort((a, b) => a - b);
  return { ms: times[0], ms_median: times[times.length >> 1], repeats: times.length, result };
}

const typed = (x) => x;
const array = (x) => Array.from(x);
const functions = [["for loop", "plain loop", "plain", true, loop, typed]];
if (typeof Math.sumPrecise === "function") {
  const exact = (x) => Math.sumPrecise(x);
  functions.push(
    ["Math.sumPrecise(Float64Array)", "Neal superaccumulator", "exact", false, exact, typed],
    ["Math.sumPrecise(Array)", "Neal superaccumulator", "exact", false, exact, array],
  );
} else {
  console.log(JSON.stringify({ ecosystem, version, function: "Math.sumPrecise", missing: true }));
}

for (const data of DATA) {
  const file = readFileSync(`${folder}/${data}.f64`);
  const x = new Float64Array(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
  for (const [name, algorithm, kind, plain, call, convert] of functions) {
    const values = convert(x);
    const { ms, ms_median, repeats, result } = measure(() => call(values));
    console.log(JSON.stringify({
      ecosystem, version, function: name, algorithm, kind, plain, data, n: x.length,
      ms, ms_median, repeats, ns_per_element: 1e6 * ms / x.length, result_bits: bits(result),
    }));
  }
}
for (const [name, , kind, , call, convert] of functions) {
  const probe_bits = PROBES.map((p) => bits(call(convert(new Float64Array(p)))));
  console.log(JSON.stringify({ ecosystem, version, function: name, kind, probe_bits }));
}

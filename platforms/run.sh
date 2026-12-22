#!/bin/bash
# Measure the kernels of np.precise_sum on this machine. One command per platform:
#
#   run.sh macos          Apple clang, Homebrew GCC, clang of the pixi environment
#   run.sh linux          GCC and clang; on x86-64 with and without AVX2, and 32-bit
#   run.sh ios            iOS simulator (on a Mac with Xcode)
#   run.sh ios-device     only build the program for an iPhone, see README.md
#   run.sh wasm           WebAssembly in Node.js, Bun, Deno, if installed
#   run.sh browser        the same in Chromium, Firefox, WebKit, through Playwright
#   run.sh wheels         build the NumPy branch for Pyodide (first time: 5 minutes)
#   run.sh pyodide        NumPy natively and in Pyodide, and the wheels, if built
#   run.sh collect        write ../results/platforms.json and print the tables
#
# Builds and raw results go to $NUMPY_SUM_ACCURACY_DATA/tasks/platforms
# (default ~/data/numpy-sum-accuracy/tasks/platforms), not into the checkout.
# SECONDS_PER_CASE (0.1), REPEATS (3) and LARGEST (1e7) can be set.
set -euo pipefail
cd "$(dirname "$0")"
work=${NUMPY_SUM_ACCURACY_DATA:-$HOME/data/numpy-sum-accuracy}/tasks/platforms
raw=$work/raw build=$work/build
seconds=${SECONDS_PER_CASE:-0.1} repeats=${REPEATS:-3} largest=${LARGEST:-1e7}
src=../numpy/numpy/_core/src
kernel=$src/umath/precise_sum_kernels.hpp
include=(-I shim -I $src/common -I $src/umath -I $src/highway -I .)
mkdir -p "$raw" "$build"

header() { (sha256sum "$kernel" 2>/dev/null || shasum -a 256 "$kernel") | cut -c1-12; }
load() { uptime | sed 's/.*averages*: *//; s/,* .*//'; }
note() { # slug label cpu: the line before each repetition
    printf '{"kind": "run", "slug": "%s", "label": "%s", "cpu": "%s", "load": %s, "date": "%s", "header": "%s"}\n' \
        "$1" "$2" "$3" "$(load)" "$(date -u +%Y-%m-%dT%H:%MZ)" "$(header)"
}

# compile <output> <C compiler> <C++ compiler> <flags...>, with NumPy's flags
compile() {
    local out=$1 cc=$2 cxx=$3
    shift 3
    $cc -O3 -DNDEBUG "$@" -w -c xsum/xsum.c -o "$out.xsum.o"
    $cxx -std=c++17 -O3 -DNDEBUG "$@" "${include[@]}" kernel_bench.cpp \
        $src/highway/hwy/abort.cc "$out.xsum.o" -o "$out"
}

# measure <slug> <label> <cpu> <command...>: one file per slug, overwritten
measure() {
    local slug=$1 label=$2 cpu=$3 i
    shift 3
    for i in $(seq "$repeats"); do
        note "$slug" "$label" "$cpu"
        "$@"
    done >"$raw/$slug.jsonl"
    echo "done: $slug (load $(load))"
}

run_native() { # slug label; uses $cpu and $pin
    [ ! -x "$build/$1" ] ||
        measure "$1" "$2" "$cpu" ${pin:-} "$build/$1" "$1" "$seconds" "$largest"
}

macos() {
    local cpu pin="" conda=../.pixi/envs/default/bin gcc=${GCC:-gcc-16} gxx=${GXX:-g++-16}
    cpu=$(sysctl -n machdep.cpu.brand_string)
    compile "$build/macos-apple" clang clang++ -ftrapping-math &
    compile "$build/macos-nosimd" clang clang++ -ftrapping-math -DNPY_DISABLE_OPTIMIZATION &
    ! command -v "$gxx" >/dev/null || compile "$build/macos-gcc" "$gcc" "$gxx" &
    [ ! -x $conda/clang++ ] ||
        compile "$build/macos-conda" $conda/clang $conda/clang++ -ftrapping-math \
            -isysroot "$(xcrun --show-sdk-path)" &
    wait
    run_native macos-apple "macOS arm64, Apple clang"
    run_native macos-gcc "macOS arm64, GCC"
    run_native macos-conda "macOS arm64, conda-forge clang"
    run_native macos-nosimd "macOS arm64, Apple clang, SIMD disabled"
}

linux() {
    local cpu pin="nice" machine
    cpu=$(sed -n 's/^model name.*: //p' /proc/cpuinfo | head -1)
    machine=$(uname -m)
    # On hybrid processors, stay on the fast cores.
    [ ! -r /sys/devices/cpu_core/cpus ] || pin="nice taskset -c $(cat /sys/devices/cpu_core/cpus)"
    # The flags of NumPy's meson_cpu/x86/meson.build
    local v2="-march=x86-64-v2 -DHWY_WANT_SSE4 -DHWY_DISABLE_PCLMUL_AES"
    local v3="-march=x86-64-v3 -DHWY_WANT_SSE4 -DHWY_DISABLE_PCLMUL_AES"
    if [ "$machine" = x86_64 ]; then
        compile "$build/linux-gcc-v2" gcc g++ $v2 &
        compile "$build/linux-gcc-v3" gcc g++ $v3 &
        compile "$build/linux-clang-v2" clang clang++ $v2 -ftrapping-math &
        compile "$build/linux-clang-v3" clang clang++ $v3 -ftrapping-math &
        compile "$build/linux-gcc-nosimd" gcc g++ $v2 -DNPY_DISABLE_OPTIMIZATION &
        compile "$build/linux-gcc-32bit" gcc g++ -m32 $v2 -mfpmath=sse ||
            echo "skipped: no 32-bit libraries" &
        wait
        run_native linux-gcc-v2 "Linux x86-64, GCC, SSE4 (x86-64-v2)"
        run_native linux-gcc-v3 "Linux x86-64, GCC, AVX2 (x86-64-v3)"
        run_native linux-clang-v2 "Linux x86-64, clang, SSE4 (x86-64-v2)"
        run_native linux-clang-v3 "Linux x86-64, clang, AVX2 (x86-64-v3)"
        run_native linux-gcc-nosimd "Linux x86-64, GCC, SIMD disabled"
        run_native linux-gcc-32bit "Linux x86 32-bit, GCC, SSE4"
    else
        compile "$build/linux-$machine-gcc" gcc g++
        run_native "linux-$machine-gcc" "Linux $machine, GCC"
    fi
}

ios() {
    local cpu udid was_off=""
    cpu="$(sysctl -n machdep.cpu.brand_string) (simulator)"
    udid=${IOS_SIMULATOR:-$(xcrun simctl list devices available |
        sed -n 's/.*(\([0-9A-F-]\{36\}\)).*/\1/p' | head -1)}
    compile "$build/ios-simulator" "xcrun --sdk iphonesimulator clang" \
        "xcrun --sdk iphonesimulator clang++" \
        -target arm64-apple-ios17.0-simulator -ftrapping-math
    xcrun simctl list devices | grep "$udid" | grep -q Booted || was_off=yes
    xcrun simctl bootstatus "$udid" -b >/dev/null
    measure ios-simulator "iOS simulator arm64, Apple clang" "$cpu" \
        xcrun simctl spawn "$udid" "$build/ios-simulator" ios-simulator "$seconds" "$largest"
    [ -z "$was_off" ] || xcrun simctl shutdown "$udid"
}

# A minimal app: `main` measures for a few seconds, prints, and exits.
ios-device() {
    local app=$build/KernelBench.app
    mkdir -p "$app"
    compile "$build/ios-device" "xcrun --sdk iphoneos clang" "xcrun --sdk iphoneos clang++" \
        -target arm64-apple-ios17.0 -ftrapping-math
    cp "$build/ios-device" "$app/KernelBench"
    cat >"$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key><string>KernelBench</string>
  <key>CFBundleIdentifier</key><string>org.example.kernelbench</string>
  <key>CFBundleName</key><string>KernelBench</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>MinimumOSVersion</key><string>17.0</string>
  <key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
  <key>UILaunchScreen</key><dict/>
</dict></plist>
PLIST
    echo "built, not signed: $app"
}

cpu_name() {
    sysctl -n machdep.cpu.brand_string 2>/dev/null ||
        sed -n 's/^model name.*: //p' /proc/cpuinfo | head -1
}

wasm_build() {
    local env=$work/env run name flags
    mkdir -p "$env" "$work/wasm"
    cp pixi.toml pixi.lock "$env/"
    pixi install --all --frozen --manifest-path "$env/pixi.toml" 2>/dev/null
    export EM_BINARYEN_ROOT=$env/.pixi/envs/binaryen
    run="pixi run --frozen --manifest-path $env/pixi.toml -e wasm"
    for name in scalar simd; do
        flags=""
        [ $name = scalar ] || flags="-msimd128"
        $run emcc -O3 -DNDEBUG $flags -w -c xsum/xsum.c -o "$work/wasm/xsum-$name.o"
        $run em++ -std=c++17 -O3 -DNDEBUG $flags -DKERNEL_BENCH_NO_MAIN "${include[@]}" \
            kernel_bench.cpp $src/highway/hwy/abort.cc "$work/wasm/xsum-$name.o" --no-entry \
            -sALLOW_MEMORY_GROWTH -sMODULARIZE -sEXPORT_ES6 -sSINGLE_FILE \
            -sENVIRONMENT=web,worker,node -sEXPORTED_RUNTIME_METHODS=HEAPF64,ccall \
            -o "$work/wasm/bench-$name.mjs"
    done 2> >(grep -v "INFO\|binaryen version" >&2)
}

wasm() {
    local cpu engine label command
    cpu=$(cpu_name)
    wasm_build
    for engine in node bun deno; do
        command -v $engine >/dev/null || continue
        case $engine in
        node) label="Node.js (V8)" command=node ;;
        bun) label="Bun (JavaScriptCore)" command=bun ;;
        deno) label="Deno (V8)" command="deno run -A" ;;
        esac
        measure "wasm-simd-$engine" "WebAssembly SIMD, $label" "$cpu" \
            $command wasm_bench.mjs "$work/wasm/bench-simd.mjs" "wasm-simd-$engine" "$seconds" "$largest"
        measure "wasm-scalar-$engine" "WebAssembly without SIMD, $label" "$cpu" \
            $command wasm_bench.mjs "$work/wasm/bench-scalar.mjs" "wasm-scalar-$engine" "$seconds" "$largest"
    done
}

node_packages() {
    mkdir -p "$work/node"
    cp package.json package-lock.json "$work/node/"
    npm ci --prefix "$work/node" --no-audit --no-fund --silent
}

browser() {
    local cpu engine name label
    cpu=$(cpu_name)
    node_packages
    [ -f "$work/wasm/bench-simd.mjs" ] || wasm_build
    for engine in chromium firefox webkit; do
        # Does nothing if this version is installed already, and removes no other version.
        PLAYWRIGHT_SKIP_BROWSER_GC=1 node "$work/node/node_modules/playwright-core/cli.js" \
            install --no-shell $engine >/dev/null
        for name in simd scalar; do
            label="WebAssembly SIMD"
            [ $name = simd ] || label="WebAssembly without SIMD"
            measure "wasm-$name-$engine" "$label, browser: $engine" "$cpu" \
                node browser_bench.mjs $engine "$work/wasm" bench-$name.mjs \
                "wasm-$name-$engine" "$seconds" "$largest"
        done
    done
}

# As in NumPy's CI (.github/workflows/emscripten.yml), once as there and once
# with WebAssembly SIMD, which NumPy does not switch on today.
wheels() {
    local top=$work/pyo name flags
    mkdir -p "$top"
    if [ ! -x "$top/venv/bin/pyodide" ]; then
        uv venv --quiet --python 3.14 "$top/venv"
        uv pip install --quiet --python "$top/venv" pyodide-build==0.39.4
    fi
    export PATH="$top/venv/bin:$PATH" PYODIDE_XBUILDENV_PATH=$top/xbuildenv
    command pyodide xbuildenv install 314.0.8
    command pyodide xbuildenv install-emscripten
    source "$(find "$top/xbuildenv" -maxdepth 3 -name emsdk_env.sh | head -1)"
    for name in plain simd; do
        flags=""
        [ $name = plain ] || flags="-msimd128"
        # --checksum without --times: only changed files are compiled again.
        rsync -rl --checksum --exclude .git --exclude .pixi --exclude build ../numpy/ "$top/src-$name/"
        (
            cd "$top/src-$name"
            CFLAGS=$flags CXXFLAGS=$flags command pyodide build . -o "$top/dist-$name" -Cbuild-dir=build \
                "-Csetup-args=--cross-file=$PWD/tools/ci/emscripten/emscripten.meson.cross" \
                -Csetup-args=-Dblas=none -Csetup-args=-Dlapack=none >"$top/$name.log" 2>&1
        ) || { echo "failed, see $top/$name.log"; return 1; }
        ls "$top/dist-$name"
    done
}

pyodide() {
    local cpu wheel
    cpu=$(cpu_name)
    node_packages
    [ -f "$work/wasm/bench-simd.mjs" ] || wasm_build
    measure numpy-pyodide "NumPy in Pyodide" "$cpu" \
        node pyodide_bench.mjs "$work" "$seconds"
    for wheel in "$work"/pyo/dist-plain/*.whl; do
        [ ! -f "$wheel" ] || measure prototype-pyodide "NumPy prototype in Pyodide" "$cpu" \
            node pyodide_bench.mjs "$work" "$seconds" "$wheel"
    done
    for wheel in "$work"/pyo/dist-simd/*.whl; do
        [ ! -f "$wheel" ] || measure prototype-pyodide-simd "NumPy prototype in Pyodide, built with SIMD" "$cpu" \
            node pyodide_bench.mjs "$work" "$seconds" "$wheel"
    done
    measure numpy-native "NumPy, native" "$cpu" \
        uv run --quiet --no-project --python 3.14 --with numpy==2.4.6 \
        python numpy_bench.py "$work/data" "$seconds"
}

collect() { python3 collect.py "$raw" ../results/platforms.json; }

for task in "${@:?name a platform, see the comments in this file}"; do "$task"; done

#!/bin/bash
# Shortcut script to build and run TWINFALL

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Config file passed to the binary. Each test case owns its config at data/<case>/config.json;
# CASE picks one. Override with: TWINFALL_CONFIG=/path/to/x.json ./run.sh
CONFIG_FILE="${TWINFALL_CONFIG:-}"
# Build directory. Override with: TWINFALL_BUILD=build-thrust ./run.sh CASE
BUILD_DIR="${TWINFALL_BUILD:-build}"

list_cases() {
    for dir in "${SCRIPT_DIR}"/data/*/; do
        dir="${dir%/}"
        local modes=""
        [[ -f "${dir}/config_static.json" ]]    && modes+=" --static"
        [[ -f "${dir}/config_transient.json" ]] && modes+=" --transient"
        [[ -f "${dir}/config.json" || -n "${modes}" ]] || continue
        echo "    ${dir##*/}${modes:+   (${modes# })}"
    done
}

print_usage() {
        cat <<EOF
Usage:
  ./run.sh CASE [--static|--transient]
  ./run.sh path/to/config.json
  ./run.sh --build    only configure and build, no run
  ./run.sh --test [CTEST_ARGS]   build and run the test suite (e.g. --test -L unit)

Arguments:
    CASE        Test case to run: a directory name under data/ holding a config.json.
                May also be a direct path to a config file.
    --static    Use data/CASE/config_static.json instead of config.json
    --transient Use data/CASE/config_transient.json instead of config.json

Everything else (input file, number of steps, start step, output cadence) is set in the
config. Paths in a config are relative to that config file. To restart, set start_step in
the config: the checkpoint of that step is looked for in data/CASE/ and its RUN_*/ folders.

Available cases:
$(list_cases)

Examples:
    ./run.sh kakouris_1
    ./run.sh Torrioni --static
    ./run.sh Torrioni --transient
    ./run.sh Hanging_block --static
EOF
}

# Configure (first time only) and build TWINFALL incrementally in BUILD_DIR, and stay there
build_twinfall() {
    # Create build directory if it doesn't exist
    if [ ! -d "${BUILD_DIR}" ]; then
        echo "Creating build directory ${BUILD_DIR}..."
        mkdir "${BUILD_DIR}"
    fi

    cd "${BUILD_DIR}" || exit 1

    # Configure on first use, and again if the cache holds another build type (e.g. a Debug
    # configuration left in this directory), so runs always use the optimized build
    if [ ! -f "CMakeCache.txt" ] || ! grep -q "^CMAKE_BUILD_TYPE:STRING=Release$" CMakeCache.txt; then
        echo "Configuring with CMake (Release)..."
    
        # Detect compiler
        if command -v g++ &>/dev/null; then
            CXX_COMPILER="g++"
        elif command -v clang++ &>/dev/null; then
            CXX_COMPILER="clang++"
        fi

        # Base flags (work on both GCC and Clang)
        PERF_FLAGS="-O3 -march=native -funroll-loops -ffast-math -DNDEBUG"

        # GCC-specific extras
        if [[ "${CXX_COMPILER}" == "g++"  ]]; then
            PERF_FLAGS="${PERF_FLAGS} -ftree-vectorize -fomit-frame-pointer"
        fi

        cmake .. \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CXX_COMPILER="${CXX_COMPILER}" \
            -DCMAKE_CXX_FLAGS="${PERF_FLAGS}"
    fi

    # Incremental build (only compiles changed files)
    echo "Building (incremental)..."
    cmake --build .
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
        print_usage
        exit 0
fi

# --build: only configure and build, no run (apptainer/submit.sh uses it for its build job)
if [[ "${1:-}" == "--build" ]]; then
    echo "Build only, in ${BUILD_DIR}"
    build_twinfall
    echo "Build done: ${BUILD_DIR}/TWINFALL"
    exit 0
fi

# --test: build the test suite in its own folder and run it; the remaining arguments go to
# ctest, e.g. ./run.sh --test -L unit, or ./run.sh --test -R Constitutive
if [[ "${1:-}" == "--test" ]]; then
    shift
    TEST_DIR="${BUILD_DIR}-tests"
    # the numerical flags of the runs (-ffast-math), so that the tests check the code that
    # runs; no -march=native, since the tests also run on other machines (CI)
    echo "Test suite, in ${TEST_DIR}, ctest arguments: ${*:-none}"
    cmake -S . -B "${TEST_DIR}" -DCMAKE_BUILD_TYPE=Release -DTWINFALL_TESTS=ON \
        -DCMAKE_CXX_FLAGS="-funroll-loops -ffast-math"
    cmake --build "${TEST_DIR}" -j "$(nproc)"
    export OPENBLAS_NUM_THREADS=1
    ctest --test-dir "${TEST_DIR}" -j "$(nproc)" --output-on-failure "$@"
    exit $?
fi

# --static / --transient may appear anywhere; take them out so the positional
# arguments below keep their meaning
MODE=""
POSITIONAL=()
for arg in "$@"; do
    case "${arg}" in
        --static|--transient)
            if [[ -n "${MODE}" && "${MODE}" != "${arg#--}" ]]; then
                echo "Error: --static and --transient are mutually exclusive."
                exit 1
            fi
            MODE="${arg#--}"
            ;;
        *) POSITIONAL+=("${arg}") ;;
    esac
done
set -- "${POSITIONAL[@]}"

# The first argument selects the test case, either by name under data/ or as a path to a
# config file.
if [[ -n "${MODE}" ]]; then
    if [[ -z "${1:-}" || ! -d "${SCRIPT_DIR}/data/$1" ]]; then
        echo "Error: --${MODE} needs a test case name under data/ as first argument."
        exit 1
    fi
    CONFIG_FILE="${SCRIPT_DIR}/data/$1/config_${MODE}.json"
    if [[ ! -f "${CONFIG_FILE}" ]]; then
        echo "Error: case '$1' has no config_${MODE}.json."
        exit 1
    fi
    shift
elif [[ -n "${1:-}" ]]; then
    if [[ -f "${SCRIPT_DIR}/data/$1/config.json" ]]; then
        CONFIG_FILE="${SCRIPT_DIR}/data/$1/config.json"
        shift
    elif [[ "$1" == *.json && -f "$1" ]]; then
        CONFIG_FILE="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
        shift
    fi
fi

if [[ -z "${CONFIG_FILE}" ]]; then
    if [[ -n "${1:-}" ]]; then
        echo "Error: unknown test case '$1' (no data/$1/config.json, and not a config file path)."
    else
        echo "Error: no test case given."
    fi
    echo "Usage: ./run.sh CASE [--static|--transient]"
    echo "Available cases:"
    list_cases
    exit 1
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Error: config file not found: ${CONFIG_FILE}"
    exit 1
fi

if [[ $# -gt 0 ]]; then
    echo "Error: unexpected argument(s): $*"
    echo "Steps, start step, output cadence and input file are set in the config: ${CONFIG_FILE}"
    exit 1
fi

echo "Building and running TWINFALL..."
echo "Config: ${CONFIG_FILE}"

if [[ "${TWINFALL_SKIP_BUILD:-0}" == 1 ]]; then
    # set by apptainer/submit.sh: a build job compiled TWINFALL before this run was queued
    echo "Build skipped (TWINFALL_SKIP_BUILD=1), using ${BUILD_DIR}/TWINFALL"
    if [[ ! -x "${BUILD_DIR}/TWINFALL" ]]; then
        echo "Error: ${BUILD_DIR}/TWINFALL not found; build it with: ./run.sh --build"
        exit 1
    fi
    cd "${BUILD_DIR}"
else
    build_twinfall
fi

# More BLAS threads are slower on our 2D matrices
export OPENBLAS_NUM_THREADS=1

echo "Build successful! Running TWINFALL..."
./TWINFALL --config="${CONFIG_FILE}"
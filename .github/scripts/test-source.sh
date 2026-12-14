#!/usr/bin/env bash
set -euo pipefail

if output="$(cmake -S . -B build/rejected-x86 \
    -DCMAKE_OSX_ARCHITECTURES=x86_64 2>&1)"; then
  echo "x86_64 configuration unexpectedly succeeded" >&2
  exit 1
fi
printf '%s\n' "$output"
grep -F "supports only CMAKE_OSX_ARCHITECTURES=arm64" <<<"$output"

cmake -S . -B build/sanitize \
  -DCMAKE_BUILD_TYPE=Debug \
  -DMG_BUILD_PYTHON=OFF \
  -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build/sanitize -j 3
ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  MG_FORCE_CPU=1 ctest --test-dir build/sanitize --output-on-failure
cmake --install build/sanitize --prefix build/install-check
test -f build/install-check/include/mg.h
test -f build/install-check/include/mg_version.h
printf '#include "mg.h"\nconst char *v = MG_VERSION_STRING;\n' |
  cc -x c -fsyntax-only -Ibuild/install-check/include -

for minor in 10 11 12 13 14; do
  echo "::group::CPython 3.$minor"
  test_env="$RUNNER_TEMP/metal-graph-ci-3.$minor"
  "python3.$minor" -m venv "$test_env"
  python_exe="$test_env/bin/python"
  numpy_spec="numpy>=2"
  if [[ "$minor" = 10 ]]; then
    numpy_spec="numpy==1.24.0"
  fi
  "$python_exe" -m pip install --upgrade pip
  "$python_exe" -m pip install \
    "$numpy_spec" "networkx>=3.4" "scipy>=1.11" "nanobind>=2.13" "pytest>=8"
  build_dir="build/cp3$minor"
  cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DPython_EXECUTABLE="$python_exe"
  cmake --build "$build_dir" -j 3
  MG_REQUIRE_GPU=1 ctest --test-dir "$build_dir" --output-on-failure
  MG_REQUIRE_GPU=1 PYTHONPATH=python "$python_exe" -m pytest tests -v -ra --durations=15
  echo "::endgroup::"
done

python_exe="$RUNNER_TEMP/metal-graph-ci-3.13/bin/python"
cmake -S . -B build/atomic-ref-fallback \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DPython_EXECUTABLE="$python_exe" \
  -DCMAKE_CXX_FLAGS=-DMG_ATOMIC_REF_FALLBACK
cmake --build build/atomic-ref-fallback --target _core -j 3
MG_REQUIRE_GPU=1 PYTHONPATH=python "$python_exe" -m pytest \
  tests/test_wcc_cpu_parallel.py tests/test_wcc_gpu_concurrency.py -q

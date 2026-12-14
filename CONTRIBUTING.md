# Contributing

metal-graph targets Apple Silicon Macs running macOS 14 or newer. Native
development requires Xcode with the Metal compiler, CMake 3.24+, and
CPython 3.10–3.14.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[test]"

cmake -S . -B build/dev \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build/dev -j
```

The CMake developer build copies the native extension into
`python/metal_graph/`. Run the complete correctness suite with both CPU and
GPU paths enabled:

```bash
MG_REQUIRE_GPU=1 PYTHONPATH=python python -m pytest tests -q -ra
MG_REQUIRE_GPU=1 ctest --test-dir build/dev --output-on-failure
```

Build and smoke-test a single local wheel:

```bash
env -u MACOSX_DEPLOYMENT_TARGET python -m build --wheel
python -m pip install --force-reinstall dist/*.whl
cd /tmp
python -c "import metal_graph as mg; print(mg.__version__, mg.has_gpu())"
```

Unsetting the ambient variable makes this exercise the deployment target
declared by the project rather than silently substituting a shell setting.

## Production wheels

The `production wheels` workflow builds five interpreter-specific wheels:
CPython 3.10–3.14, each targeting only Apple Silicon and macOS 14 or newer.
Stable-ABI (`abi3`), Intel, universal2, Linux, Windows, PyPy, and free-threaded
Python wheels are intentionally outside the current release scope.

Production builds use the exact package versions in
`.github/wheel-build-requirements.txt`. Each workflow artifact includes the
wheels, SHA-256 hashes, the cibuildwheel log, and a per-wheel environment
record containing the Xcode, macOS SDK, CMake, nanobind, and
scikit-build-core versions that actually built it.

Every wheel is inspected as a standalone artifact. The release gate verifies
its metadata and RECORD hashes, bundled licenses, embedded README, arm64
Mach-O and macOS 14 minimum, Apple-only dynamic dependencies, code signature,
and the complete embedded Metal kernel library. A GitHub-hosted macOS 26
Apple Silicon runner builds the macOS 14-targeted wheels. cibuildwheel
installs each wheel outside the checkout with `PYTHONPATH` unset, runs strict
Twine and `pip check`, and exercises the forced-CPU path. A separate macOS 26
job validates forced-GPU execution with those same wheels. For a release
tag, a maintainer verifies the artifact hashes and tests all five wheels in
forced-CPU mode on macOS 14 and forced-GPU mode on macOS 15.

## Releasing

Releases use GitHub Trusted Publishing; there are no long-lived PyPI tokens.
The `testpypi` and `pypi` GitHub environments accept only tags matching `v*`.
The tag must exactly match the version in `pyproject.toml`, which is the
project's single source of truth.

After the release changes have passed pull-request checks and landed on
`main`, push that exact tag (for example, `v0.1.3`). The production-wheel
workflow then:

1. runs lint, native sanitizers, and the complete CPU/GPU correctness suite
   against the exact tagged commit;
2. builds, validates, and CPU-smoke-tests all five macOS 14-targeted wheels
   on macOS 26 Apple Silicon;
3. installs the same five wheels on macOS 14 Apple Silicon for CPU smoke
   tests and on macOS 15 Apple Silicon for GPU smoke tests;
4. publishes those same artifacts to TestPyPI only after all correctness and
   wheel checks pass;
5. installs the TestPyPI wheel and exercises CPU and forced-GPU
   operations;
6. publishes to PyPI only after that smoke test succeeds; and
7. repeats the installation and runtime checks from PyPI.

For the macOS 14 and 15 checks, download the tagged run's artifact
`metal-graph-wheels-COMMIT` from GitHub Actions and extract it in a directory
outside the source checkout. On each arm64 runtime, check out the tag
and run `bash .github/scripts/smoke-macos-wheels.sh /path/to/artifact`.
The script uses `uv` to install the five interpreters and writes
`macos14-proof.txt` or `macos15-proof.txt` after all five smoke tests pass.
Use a macOS 15 machine or VM with Metal available for its GPU check.

Copy the proof back to your release checkout if needed and submit it with
your repository write credentials. Set `artifact_dir` to the extracted
artifact directory, `major` to 14 or 15, and use the commit and numeric
run ID from the tag's production-wheels run:

```bash
digest="$(shasum -a 256 "$artifact_dir/wheel-provenance/SHA256SUMS" | cut -d ' ' -f1)"
proof_ref="refs/notes/macos-smoke/$run_id/$major/$digest"
git notes --ref="$proof_ref" add -F "$artifact_dir/macos$major-proof.txt" "$release_commit"
git push origin "$proof_ref:$proof_ref"
```

The workflow validates both notes on the tagged commit and checks the
hashes of all five wheels before it publishes to TestPyPI.

Do not rerun a partially published release with altered artifacts or use
`skip-existing`. If a release fails after any upload, diagnose the existing
immutable release and publish a new version.

## C ABI

Configure without Python and install into an isolated prefix:

```bash
cmake -S . -B build/c-api \
  -DCMAKE_BUILD_TYPE=Release \
  -DMG_BUILD_PYTHON=OFF
cmake --build build/c-api -j
cmake --install build/c-api --prefix build/prefix
```

This installs `include/mg.h`, `lib/libmetalgraph.dylib`, and license notices.
The C smoke test, the CPU worker-pool stress test, and the exported-symbol
allowlist run through CTest.

HITS keeps its existing output arrays and return status: reaching `max_iter`
still returns `MG_OK` with the current scores. Read its convergence metadata
on the same thread immediately after the successful call, before another
algorithm replaces it:

```c
/* g and caller-allocated float[V] arrays hubs/authorities already exist. */
int iterations, converged;
double final_delta_l1;
mg_stop_reason reason;
mg_status status = mg_hits(g, 1e-5, 100, hubs, authorities, &iterations);
if (status == MG_OK) {
    mg_last_run_convergence(&converged, &reason, &final_delta_l1);
    if (reason == MG_STOP_MAX_ITER) {
        /* Scores are available, but the convergence test did not pass. */
    }
}
```

`mg_last_run_convergence()` reads the last recorded algorithm run on
the calling thread. All three output pointers are optional (`NULL` is
allowed). For HITS, `converged` is 1 or 0 and `reason` is
`MG_STOP_CONVERGED`, `MG_STOP_MAX_ITER`, or `MG_STOP_EMPTY_GRAPH`.
`final_delta_l1` is the final measured L1 change in hubs. Convergence on the
last allowed iteration is still `MG_STOP_CONVERGED`. Empty/edgeless graphs
report 1, `MG_STOP_EMPTY_GRAPH`, zero delta, and zero iterations. Other
operations, or no previous run, report -1, `MG_STOP_NOT_APPLICABLE`, and
`NAN`; these fields do not report PageRank or PPR convergence.

## Benchmarks

Performance claims must come from `bench/run.py` on physical Apple Silicon.
Do not publish hosted-runner timing. For every numeric timing, speedup, or
comparative performance conclusion cited in project documentation, check in
and link a matched raw JSON and rendered Markdown report generated from the
same harness run, including the hardware and software metadata produced by
the harness. Exploratory or candidate results must not appear in project
documentation until that artifact pair exists. Baseline comparisons must
also use equivalent output semantics; label non-equivalent diagnostic rows
as context rather than gate evidence.

Keep changes focused, add regression tests for behavior changes, and run the
build, CTest, Python tests, and wheel smoke test before merging.

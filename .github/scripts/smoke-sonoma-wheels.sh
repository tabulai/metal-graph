#!/usr/bin/env bash
set -euo pipefail

artifact_dir="$(cd "${1:?path to the downloaded wheel artifact is required}" && pwd)"
project_dir="$(cd "$(dirname "$0")/../.." && pwd)"
test "$(uname -m)" = "arm64"
os_version="$(sw_vers -productVersion)"
[[ "$os_version" =~ ^14(\.[0-9]+){0,2}$ ]]

manifest="$artifact_dir/wheel-provenance/SHA256SUMS"
(cd "$artifact_dir" && shasum -a 256 -c "$manifest")

proof_dir="$(mktemp -d)"
trap 'rm -rf "$proof_dir"' EXIT
cd "$proof_dir"
uv python install 3.10 3.11 3.12 3.13 3.14

for minor in 10 11 12 13 14; do
  python_tag="cp3$minor"
  wheels=("$artifact_dir"/wheelhouse/*-"$python_tag-$python_tag"-macosx_14_0_arm64.whl)
  test "${#wheels[@]}" -eq 1
  test -f "${wheels[0]}"
  "$(uv python find --managed-python "3.$minor")" -m venv "$proof_dir/$python_tag"
  proof_python="$proof_dir/$python_tag/bin/python"
  "$proof_python" -I --version
  env -u PYTHONPATH "$proof_python" -I -m pip install --only-binary=:all: "${wheels[0]}"
  env -u PYTHONPATH -u MG_REQUIRE_GPU -u MG_METALLIB MG_FORCE_CPU=1 \
    "$proof_python" -I "$project_dir/tests/wheel_smoke.py" \
    --expect cpu --project-root "$project_dir" --require-macos-major 14
  env -u PYTHONPATH "$proof_python" -I -m pip check
done

{
  printf '%s\n' 'metal-graph Sonoma wheel smoke' "macOS=$os_version" 'arch=arm64'
  cat "$manifest"
} > "$artifact_dir/sonoma-proof.txt"
printf 'Sonoma smoke tests passed: %s\n' "$artifact_dir/sonoma-proof.txt"

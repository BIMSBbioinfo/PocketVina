#!/usr/bin/env bash
# Install the actual artifact outside the checkout. Hosted runners need no GPU for these checks.
set -euo pipefail
root=$PWD
wheels=("$root"/dist/pocketvina-*.whl)
test "${#wheels[@]}" -eq 1

# No arguments keeps local builds independent of uv. CI also passes managed
# interpreter versions to exercise the exact release artifact without rebuilding.
check_wheel() (
    local work
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    cd "$work"
    unset JAVA_HOME POCKETVINA_ENGINE PYTHONPATH
    "$1" -V
    "$1" -m venv venv
    source venv/bin/activate
    python -m pip install "${wheels[0]}"
    python -m pip check
    pocketvina --version
    pocketvina setup gpu --help
    python - <<'PY'
import os
import subprocess
import sys
from pathlib import Path

import jdk4py
from pocketvina import engine, p2rank

assert Path(p2rank.java_command()) == jdk4py.JAVA
assert p2rank.check_java() == 21
exe = engine.engine_path()
assert os.access(exe, os.X_OK)
if sys.platform == "linux":
    site = Path(exe).resolve().parents[1]
    if not site.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Expected the installed engine, got {exe}")
    loader, = (site / "pocketvina.libs").glob("libOpenCL-*.so*")
    trace = subprocess.run([exe, "--version"], check=True, text=True, capture_output=True,
                           env=dict(os.environ, LD_DEBUG="libs", LD_BIND_NOW="1"))
    paths = [Path(line.split("calling init: ", 1)[1].strip()).resolve()
             for line in trace.stderr.splitlines() if "calling init: " in line and "libOpenCL" in line]
    if paths != [loader]:
        raise RuntimeError(f"Unexpected OpenCL loader: {paths}")
    print("Installed wheel loaded", loader, trace.stdout.strip())
else:
    subprocess.run([exe, "--version"], check=True)
assert "--check-gpu" in subprocess.check_output([exe, "--help"], text=True)
# A bad preference must fail before driver discovery, even on a runner without a GPU.
probe = subprocess.run([exe, "--check-gpu"], env=dict(os.environ, POCKETVINA_GPU_VENDOR="invalid"),
                       capture_output=True, text=True)
assert probe.returncode and "Invalid POCKETVINA_GPU_VENDOR" in probe.stderr, probe
PY

    # Exercise the installed entry point, ligand preparation and output reader using the test engine.
    fixture="$root/tests/data/legacy_run/proteins"
    head -n 3 "$root/example/ligands.txt" > ligands.csv
    POCKETVINA_ENGINE="$root/tests/fake_engine.py" pocketvina dock \
      --proteins "$fixture/structures" --pockets-dir "$fixture/pockets" \
      --ligands ligands.csv --out results --top-pockets 1
    python - <<'PY'
from pocketvina import Results

with Results("results") as results:
    assert results.pairs()["vina"].notna().sum() == 2
PY
)

if (( $# == 0 )); then
    check_wheel python
else
    uv python install --no-bin "$@"
    for version in "$@"; do
        interpreter=$(uv python find --managed-python "$version")
        check_wheel "$interpreter"
    done
fi

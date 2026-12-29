#!/usr/bin/env bash
# Reproduce the controlled checks on this Linux host in an activated jrt environment.
set -euo pipefail
evidence=$(dirname "$0")
out=$(mktemp -d)
echo "Saving evidence in $out"
git rev-parse HEAD > "$out/revision.txt"
git status --short --branch >> "$out/revision.txt"
python -V >> "$out/revision.txt"
python -m pip list --format=freeze > "$out/environment.txt"
python -m pip check
python tests/architecture.py > "$out/architecture.txt"

# Local to these checks. Parent and child both need memory for prediction and replay.
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
for backend in cpu cuda; do
    dest="$out/$backend"
    mkdir -p "$dest/tmp"
    export JAX_PLATFORMS="$backend" TMPDIR="$dest/tmp"
    if [[ "$backend" == cpu ]]; then
        unset XLA_FLAGS
        runner=(taskset -c 0 python)
    else
        export XLA_FLAGS=--xla_gpu_autotune_level=0
        runner=(python)
        nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv \
            | tee "$dest/nvidia-smi.txt"
    fi
    echo "Checking $backend"
    "${runner[@]}" -I "$evidence/controls.py" > "$dest/controls.json"
    for layer in 0 1 2 3 4; do
        "${runner[@]}" -m pytest --layer "$layer" -rs 2>&1 | tee "$dest/layer-$layer.txt"
    done
    "${runner[@]}" -m pytest -rs 2>&1 | tee "$dest/full.txt"
    "${runner[@]}" -I "$evidence/../2026-12-29-m07/workflow.py" "$dest" 2>&1 | tee "$dest/workflow.txt"
done
python -I "$evidence/compare.py" "$out/cpu" "$out/cuda" | tee "$out/comparison.json"

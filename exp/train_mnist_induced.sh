#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}/src/engression:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"

for path in joint joint_reversed_beta; do
    run_dir="${PROJECT_ROOT}/res/models/mnist/posterior_induced_${path}"
    if [[ -f "${run_dir}/final.pt" ]]; then
        continue
    fi
    args=(
        --config "${PROJECT_ROOT}/exp/configs/train_mnist_induced_${path}.yaml"
        --result-dir "${run_dir}"
        --snapshot-dir "${run_dir}/snapshots"
    )
    if [[ -f "${run_dir}/latest.pt" ]]; then
        args+=(--resume "${run_dir}/latest.pt")
    fi
    "${PYTHON_BIN}" -u -m exp.train_mnist "${args[@]}" data.download=true "$@"
done

#!/usr/bin/env bash
# Usage: NNODES=<nodes> NPROC_PER_NODE=<GPUs per node> bash train.sh <training script> [arguments for the training script]
# Example: NNODES=1 NPROC_PER_NODE=4 bash train.sh src/Transformer-XL/pytorch/train.py --comp_scheme powersgd --adaptive_comp_framework gencomp_a --error_measure CosSim

set -euo pipefail

NNODES="${NNODES:?set NNODES to the number of nodes}"
NPROC_PER_NODE="${NPROC_PER_NODE:?set NPROC_PER_NODE to the number of GPUs per node}"
SCRIPT="$1"
shift

# The training scripts resolve their default paths (data, outputs) from their own folder
cd "$(dirname "$SCRIPT")"

if [[ "$NNODES" -gt 1 ]]; then
    torchrun --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" --rdzv_backend=c10d --rdzv_endpoint="${MASTER_ADDR:?}:${MASTER_PORT:?}" "$(basename "$SCRIPT")" "$@"
else
    torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" "$(basename "$SCRIPT")" "$@"
fi

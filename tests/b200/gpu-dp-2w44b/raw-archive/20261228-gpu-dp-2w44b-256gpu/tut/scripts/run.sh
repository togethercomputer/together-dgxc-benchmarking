#!/bin/bash
# run.sh: launch Llama 3.1 8B (BF16, mock data) with torchrun on THIS node.
#
#   ./run.sh --nodes 1 --gpus-per-node 1                     # Lab 01
#   ./run.sh --nodes 1 --gpus-per-node 8                     # Lab 04
#   ./run.sh --nodes 2 --gpus-per-node 8 --node-rank 0 --master-addr <ip of node 0>   # Lab 05, on node 0
#   ./run.sh --nodes 2 --gpus-per-node 8 --node-rank 1 --master-addr <ip of node 0>   # Lab 05, on node 1
#
# Weak scaling: every GPU always gets 16 sequences per step, so
#   global batch size (GBS) = 16 x total GPUs.
# The script prints the full torchrun command before running it.
set -euo pipefail
NODES=1; GPN=8; NODE_RANK=0; MASTER_ADDR=127.0.0.1; MASTER_PORT=29500
STEPS=30; PER_GPU=16; OUT=/workspace/runs; EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --nodes) NODES=$2; shift 2;;
    --gpus-per-node) GPN=$2; shift 2;;
    --node-rank) NODE_RANK=$2; shift 2;;
    --master-addr) MASTER_ADDR=$2; shift 2;;
    --master-port) MASTER_PORT=$2; shift 2;;
    --steps) STEPS=$2; shift 2;;
    --per-gpu-batch) PER_GPU=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    *) EXTRA+=("$1"); shift;;
  esac
done
WORLD=$((NODES * GPN)); GBS=$((PER_GPU * WORLD))
NAME=llama8b-${WORLD}gpu-n${NODES}-rank${NODE_RANK}
mkdir -p "$OUT"
source "$(dirname "$(realpath "$0")")/env.sh"
# Use only the first GPN GPUs of this node (0..GPN-1).
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPN - 1)))
cd /opt/Megatron-Bridge/scripts/performance
CMD=(torchrun
  --nnodes "$NODES" --nproc-per-node "$GPN" --node-rank "$NODE_RANK"
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT"
  run_script.py
  --model_family_name llama --model_recipe_name llama3_8b
  --gpu b200 --compute_dtype bf16
  --num_gpus "$WORLD" --gpus_per_node "$GPN"
  --global_batch_size "$GBS" --max_steps "$STEPS"
  --data mock --tokenizer_type NullTokenizer --vocab_size 128256
  train.manual_gc=true train.manual_gc_interval=100
  "${EXTRA[@]}")
echo "[run.sh] world=$WORLD GPUs (nodes=$NODES x $GPN), GBS=$GBS, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[run.sh] cd $PWD && ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "$OUT/$NAME.log"

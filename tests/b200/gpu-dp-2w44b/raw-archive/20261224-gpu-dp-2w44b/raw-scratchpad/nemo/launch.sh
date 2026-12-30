#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Launches scripts/performance/run_script.py on one node with torchrun, adding what
# setup_experiment.py would: the perf environment, manual GC and per-rank NUMA binding.
# The caller (a Kubernetes pod, or any launcher without Slurm) sets up the cluster side.
#
# Contract with the caller:
#   NNODES, NODE_RANK, MASTER_ADDR     required
#   MASTER_PORT=29500 GPUS_PER_NODE=8  optional
#   MBRIDGE_DIR=/opt/Megatron-Bridge   Megatron-Bridge checkout in the image
#   PERF_ENV=1                         0 runs bare torchrun, for A/B runs
#   network env (NCCL_IB_HCA, NCCL_SOCKET_IFNAME, SHARP, ...) is the caller's
#
# Arguments go to run_script.py as is; --num_gpus is added. A Hydra override given here
# replaces the default for the same key. Example:
#   launch.sh --model_family_name nemotronh --model_recipe_name nemotron_3_nano --gpu b200 \
#     --compute_dtype fp8_mx --global_batch_size 512 --max_steps 60 \
#     --data mock --tokenizer_type NullTokenizer --vocab_size 131072

set -euo pipefail

: "${NNODES:?NNODES must be set}" "${NODE_RANK:?NODE_RANK must be set}" "${MASTER_ADDR:?MASTER_ADDR must be set}"
MASTER_PORT=${MASTER_PORT:-29500}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MBRIDGE_DIR=${MBRIDGE_DIR:-/opt/Megatron-Bridge}
PERF_ENV=${PERF_ENV:-1}

# Per-rank wrapper: run as `launch.sh --bind <cmd...>` under torchrun. Binds the rank to the
# NUMA node of its GPU, read from the GPU's PCI device as utils/executors.py does.
if [ "${1:-}" = --bind ]; then
  shift
  : "${LOCAL_RANK:?LOCAL_RANK must be set by torchrun}"
  pci=$(nvidia-smi -i "$LOCAL_RANK" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null |
    tr '[:upper:]' '[:lower:]' | tr -d '[:space:]' | sed -E 's/^00000000:/0000:/') || pci=""
  numa=$(cat "/sys/bus/pci/devices/$pci/numa_node" 2>/dev/null || echo -1)
  if [[ "$numa" =~ ^[0-9]+$ ]]; then
    exec numactl --cpunodebind="$numa" --membind="$numa" "$@"
  fi
  echo "[launch.sh] local_rank=$LOCAL_RANK gpu_pci=$pci: no NUMA node ($numa), running unbound" >&2
  exec "$@"
fi

defaults=()
launch=(python run_script.py)
if [ "$PERF_ENV" = 1 ]; then
  # setup_experiment.py: PERF_ENV_VARS and PerfEnvPlugin. Set only when the caller has not.
  : "${TORCH_NCCL_AVOID_RECORD_STREAMS:=1}" "${TOKENIZERS_PARALLELISM:=False}" "${NCCL_NVLS_ENABLE:=0}"
  : "${NVTE_NORM_FWD_USE_CUDNN:=1}" "${NVTE_NORM_BWD_USE_CUDNN:=1}" "${TORCH_NCCL_HIGH_PRIORITY:=1}"
  : "${PYTORCH_CUDA_ALLOC_CONF:=expandable_segments:True}" "${NCCL_GRAPH_REGISTER:=0}"
  : "${CUDA_DEVICE_MAX_CONNECTIONS:=32}"
  : "${NVTE_FWD_LAYERNORM_SM_MARGIN:=20}" "${NVTE_BWD_LAYERNORM_SM_MARGIN:=20}"
  export TORCH_NCCL_AVOID_RECORD_STREAMS TOKENIZERS_PARALLELISM NCCL_NVLS_ENABLE \
    NVTE_NORM_FWD_USE_CUDNN NVTE_NORM_BWD_USE_CUDNN TORCH_NCCL_HIGH_PRIORITY \
    PYTORCH_CUDA_ALLOC_CONF NCCL_GRAPH_REGISTER CUDA_DEVICE_MAX_CONNECTIONS \
    NVTE_FWD_LAYERNORM_SM_MARGIN NVTE_BWD_LAYERNORM_SM_MARGIN

  # HybridEP inside one NVLink domain of GPUS_PER_NODE GPUs (no multi-node NVLink).
  # EP ranks per domain is min(EP, GPUS_PER_NODE): set HYBRID_EP_RANKS for models with EP < 8.
  : "${NVLINK_DOMAIN_SIZE:=$GPUS_PER_NODE}" "${USE_MNNVL:=0}"
  : "${NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN:=${HYBRID_EP_RANKS:-$GPUS_PER_NODE}}"
  : "${NUM_OF_TOKENS_PER_CHUNK_COMBINE_API:=128}"
  export NVLINK_DOMAIN_SIZE USE_MNNVL NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN NUM_OF_TOKENS_PER_CHUNK_COMBINE_API

  # Without manual GC, Python's collector stalls one rank every few steps and the
  # expert-parallel all-to-all makes every rank wait for it.
  # Skipped when the caller passes the same key, so no key is given twice.
  for kv in train.manual_gc=true train.manual_gc_interval=100; do
    [[ " $* " == *" ${kv%%=*}="* ]] || defaults+=("$kv")
  done
  launch=(bash "$(realpath "$0")" --bind python run_script.py)
fi

echo "[launch.sh] node $NODE_RANK of $NNODES, master $MASTER_ADDR:$MASTER_PORT, perf_env $PERF_ENV"
cd "$MBRIDGE_DIR/scripts/performance"
exec torchrun \
  --nnodes "$NNODES" --nproc-per-node "$GPUS_PER_NODE" --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  --no-python "${launch[@]}" \
  --num_gpus $((NNODES * GPUS_PER_NODE)) "${defaults[@]}" "$@"

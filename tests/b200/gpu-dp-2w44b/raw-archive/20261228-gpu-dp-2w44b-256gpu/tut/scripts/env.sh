# env.sh: performance environment for Llama 3.1 8B on B200.
# Source it before training:  source env.sh
# Same values our benchmark launcher (launch.sh, PERF_ENV=1) sets.
export TORCH_NCCL_AVOID_RECORD_STREAMS=1   # let NCCL free buffers early
export TOKENIZERS_PARALLELISM=False
export NCCL_NVLS_ENABLE=0                  # NVLink SHARP off (as in NVIDIA's perf setup)
export NVTE_NORM_FWD_USE_CUDNN=1 NVTE_NORM_BWD_USE_CUDNN=1
export TORCH_NCCL_HIGH_PRIORITY=1          # NCCL kernels on high-priority CUDA streams
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation
export NCCL_GRAPH_REGISTER=0
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NVTE_FWD_LAYERNORM_SM_MARGIN=20 NVTE_BWD_LAYERNORM_SM_MARGIN=20

# Perf recipes on Kubernetes (Argo)

`setup_experiment.py` launches perf runs through Slurm. On a Kubernetes cluster without Slurm,
these files run the same recipes with `torchrun run_script.py`, split in two layers:

| File | Owns | Owner |
|---|---|---|
| `launch.sh` | the training launch: perf env, manual GC, per-rank NUMA binding, torchrun | perf / training |
| `nemotron_3_nano_workflow.yaml` | the cluster side: scheduling (Argo, Indexed Job, one pod per node), image prepull, node exclusion, network env (`NCCL_IB_HCA`, socket interface, SHARP) | cluster / infra |

The contract between them is a few environment variables and one command:

```bash
export NNODES=... NODE_RANK=... MASTER_ADDR=...    # required
export MASTER_PORT=29500 GPUS_PER_NODE=8 MBRIDGE_DIR=/opt/Megatron-Bridge PERF_ENV=1   # optional
bash launch.sh --model_family_name ... --model_recipe_name ... --gpu ... --compute_dtype ... \
  --global_batch_size ... [run_script.py args] [Hydra overrides]
```

`launch.sh` adds `--num_gpus`. Any other launcher (a different workflow, an MPIJob, a plain pod)
can call it the same way. The workflow mounts it from a ConfigMap, since the NeMo image does not
ship it:

```bash
kubectl apply -f rbac.yaml                                                    # once per cluster
kubectl -n nemotron create configmap mbridge-k8s-launch --from-file=launch.sh \
  --dry-run=client -o yaml | kubectl apply -f -                               # whenever launch.sh changes
argo submit -n nemotron nemotron_3_nano_workflow.yaml -p nodes=1 -p max_steps=60
argo submit -n nemotron nemotron_3_nano_workflow.yaml -p nodes=100 -p max_steps=60
```

Rank 0's log has the step times: `kubectl -n nemotron logs <workflow>-train-0-...`.

## Launch settings that bare torchrun misses

`run_script.py` under bare `torchrun` skips what `setup_experiment.py` adds through
`PERF_ENV_VARS` and `PerfEnvPlugin`. With `PERF_ENV=1` (the default) `launch.sh` sets them itself:

- `train.manual_gc=true train.manual_gc_interval=100`, unless the caller passes either key
- per-rank NUMA binding to the NUMA node of the rank's GPU, read from its PCI device as
  `utils/executors.py` does; a rank whose GPU reports no NUMA node runs unbound
- the perf environment: `CUDA_DEVICE_MAX_CONNECTIONS=32`, `NVTE_{FWD,BWD}_LAYERNORM_SM_MARGIN=20`,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `TORCH_NCCL_HIGH_PRIORITY=1`, the cuDNN norm
  switches, and the HybridEP variables for one NVLink domain of `GPUS_PER_NODE` GPUs. EP ranks per
  domain default to `GPUS_PER_NODE`; set `HYBRID_EP_RANKS` for a model with smaller EP. Every
  variable keeps a value the caller already set.

Without manual GC, Python's automatic collector pauses one rank every 3 to 4 steps, and the EP
all-to-all makes every rank wait for it. The more nodes, the more often a step hits a pause.

Nemotron 3 Nano, MXFP8, global batch 512 per node, B200 VMs, 60 steps (steps 5-60), mean
throughput as a share of NVIDIA's DGX-B200 reference (32,768 tokens/s/GPU):

| Nodes | `perf_env=0` | `perf_env=1` | Slow steps (0 / 1) |
|---:|---:|---:|---:|
| 1 | 89.9% | 98.6% | 23 / 0 |
| 8 | 86.7% | 97.8% | 26 / 0 |
| 32 | 85.7% | 97.3% | 25 / 0 |
| 100 | 84.7% | 96.5% | 27 / 0 |

On one node, manual GC alone removes the slow steps (94.1%). The environment and NUMA binding
alone speed up each step but leave the slow steps (93.5%). Both together give 98.6%.

`-p perf_env=0` (`PERF_ENV=0`) gives the bare launch for A/B runs.

The values follow `setup_experiment.py` for B200 with HybridEP as of NeMo 26.06. Upstream's
Kubeflow path (`setup_experiment.py --kubeflow_*`) generates them from the recipe itself and would
replace `launch.sh` on clusters that run the Kubeflow Trainer.

## Parameters

| Parameter | Default | |
|---|---|---|
| `image` | `nvcr.io/nvidia/nemo:26.06.01` | container with Megatron-Bridge at `mbridge_dir` |
| `nodes` | `1` | 8 GPUs per node |
| `max_steps` | `200` | |
| `compute_dtype` | `fp8_mx` | |
| `global_batch_per_node` | `512` | |
| `exclude_nodes` | `["none"]` | node names to leave out, JSON list |
| `sharp` | `1` | NCCL CollNet over SHARP; puts the HPC-X plugin on `LD_LIBRARY_PATH` |
| `perf_env` | `1` | `PERF_ENV` for `launch.sh` |

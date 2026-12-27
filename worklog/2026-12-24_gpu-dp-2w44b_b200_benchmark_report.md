# gpu-dp-2w44b B200 benchmark report

Dec 24, 2026 · @Johnson Li

## Summary

The cluster is healthy and consistent: Nemotron 3 Nano, GPT-OSS 120B and Qwen3 30B-A3B all reach 97–99% of NVIDIA’s DGX-B200 numbers. The remaining gaps come from software, not from any node.

- **At reference:** Nemotron 3 Nano (98.5% on 1 node, 97.4% on 8 nodes), GPT-OSS 120B on 64 GPUs (98.6%) and Qwen3 30B-A3B (96.9%).
- **Qwen3 needs two fixes:** cuDNN LayerNorm off, which lifts it from 78% to 97%, and the 26.04.01 container, because on 26.06.01 it runs out of GPU memory.
- **Not comparable yet:** Nemotron 3 Super crashes with HybridEP across nodes because nvidia\_peermem is not loaded on the cluster. With the alltoall dispatcher instead, it reaches 60% (MXFP8) and 50% (NVFP4), which is not a like-for-like comparison.
- **Skipped:** Llama3 8B, because its Hugging Face repo is gated and needs a token.

No run raised a new Xid on any node, and per-node results differ by less than 2%.

## Throughput against NVIDIA

*Chart: Nano, GPT-OSS and Qwen3 run at 97–99% of NVIDIA; Super is not yet comparable (Benchmark runs on gpu-dp-2w44b, 2026-12-24 · reference: Megatron-Bridge performance summary archive, 26.04.01 DGX-B200)*

NVIDIA = 100%\
† Qwen3 with NVIDIA's launcher env (cuDNN LayerNorm off) on 26.04.01; with launch.sh as is it reaches 78%.\
\* Super ran with the alltoall dispatcher because HybridEP crashes across nodes; the reference uses HybridEP.

Qwen3’s earlier 22% gap came from cuDNN LayerNorm, which `launch.sh` turns on for every model; see Issues found.

## Results

All runs: 60 steps of mock data, statistics over steps 5–60, SHARP on for 8-node runs. NVIDIA reference numbers are from the 26.04.01 container (25.11 for Llama3).

| Benchmark | GPUs | Container | MoE dispatcher | Mean step (s) | Tokens/s/GPU | NVIDIA ref (tokens/s/GPU) | Slow steps (>5% over median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nemotron 3 Nano, MXFP8 | 8 (×8 nodes) | 26.06.01 | recipe default | 16.17–16.31 | 32,150–32,440 | 32,768 | 0 |
| Nemotron 3 Nano, MXFP8 | 64 | 26.06.01 | recipe default | 16.43 | 31,917 | 32,768 | 0 |
| GPT-OSS 120B, BF16 | 64 | 26.06.01 | HybridEP (EP 8, in-node) | 6.12 | 13,384 | 13,568 | 12 of 56 |
| Qwen3 30B-A3B, MXFP8, NVIDIA launcher env | 8 | 26.04.01 | HybridEP (EP 8, in-node) | 9.97 | 26,295 | 27,136 | 0 |
| Qwen3 30B-A3B, MXFP8, launch.sh as is | 8 (×8 nodes) | 26.04.01 | HybridEP (EP 8, in-node) | 12.30–12.52 | 20,936–21,313 | 27,136 | 0–2 |
| Nemotron 3 Super, MXFP8 | 64 | 26.06.01 | alltoall (recipe: HybridEP) | 16.94 | 3,868 | 6,400 | 0 |
| Nemotron 3 Super, NVFP4 | 64 | 26.06.01 | alltoall, CUDA graph scope without moe\_preprocess | 23.35 | 2,806 | 5,632 | 3 of 56 |
| Qwen3 30B-A3B, MXFP8 | 8 | 26.06.01 | HybridEP | about 1,100–1,260 | under 30 | 27,136 | failed: memory thrashing |
| Llama3 8B, FP8-CS and FP8-MX | 8 | — | — | — | — | 30,624 / 29,521 | skipped: gated HF repo |

GPT-OSS slow steps are mild: the slowest step took 7.34 s against a 6.00 s median.

## Per-node consistency

No node is an outlier: across the 8 nodes, single-node results vary by 0.9 points for Nano and 1.3 points for Qwen3.

| Node (gpu-dp-2w44b-…) | Nano MXFP8, % of NVIDIA | Qwen3 30B MXFP8 (launch.sh as is), % of NVIDIA |
| --- | --- | --- |
| 6k8xp | 98.3 | 77.2 |
| 8hppn | 98.4 | 78.5 |
| 9s8ts | 98.1 | 78.3 |
| bdvgv | 99.0 | 78.1 |
| ft7gd | 98.6 | 78.3 |
| gcngz | 98.8 | 78.1 |
| htxbt | 98.6 | 78.2 |
| rjr8l | 98.4 | 78.2 |

gcngz GPU 4, which has a history of corrected ECC errors, logged no new errors in any run.

## Issues found

Four software and configuration issues were found; one is fixed and the HybridEP crash has a confirmed cause. None of them points to a node.

1. **Fixed: cuDNN LayerNorm costs Qwen3 16 points.** `launch.sh` from PR #1 always sets `NVTE_NORM_FWD_USE_CUDNN=1` and `NVTE_NORM_BWD_USE_CUDNN=1`. NVIDIA’s perf launcher keeps them only for Nano and a few Llama, DeepSeek and Kimi configs, and removes them for Qwen3. A/B on four nodes at once (26.04.01): as is 78.4%, cuDNN LayerNorm off 94.2%, expandable segments off 78.7%, both off as NVIDIA’s launcher sets it 96.9%. `launch.sh` should follow NVIDIA’s per-model rule.
2. **Cause confirmed: HybridEP across nodes needs `nvidia_peermem`, which is not loaded.** The GPU operator ClusterPolicy has `driver.rdma.enabled: false`. HybridEP registers GPU memory with plain `ibv_reg_mr()` and does not check the result, so Nemotron 3 Super (EP 64) segfaults in `RDMACoordinator::allocate_combine_buffers()` on both containers. On a GPU node, `ibv_reg_mr` on GPU memory fails with EFAULT, while `ibv_reg_dmabuf_mr` on the same buffer works; NCCL uses DMA-BUF, so it is unaffected. Fix: enable peermem, or move HybridEP to DMA-BUF registration. Raised with the platform team.
3. **Qwen3 30B MXFP8 does not fit in memory on 26.06.01.** Peak active memory is 183 GB with 122 allocator retries, against 146 GB and 0 retries on 26.04.01, so each step takes about 20 minutes. With NVIDIA’s launcher env (expandable segments off) it fails with out of memory. Micro-batch 2 with per-layer CUDA graphs runs, but only at 39%. Use 26.04.01 for this model.
4. **Super NVFP4 with alltoall** fails an assertion (`cuda_sync_point must be after cuda_dtoh_point`) when CUDA graphs cover `moe_preprocess`. It runs once that scope is removed. Turning cuDNN LayerNorm off does not help Super: MXFP8 60.4% to 60.7%, NVFP4 49.8% to 50.0%.

Among the B200 Nemotron recipes, only Super MXFP8 and NVFP4 use HybridEP across nodes; Nano (EP 8) and Super BF16 (EP 8) stay within one node. DeepSeek V3 (V2 configs, EP 32) and Qwen3-Next 80B (EP 64) use DeepEP across nodes and were not tested.

Llama3 8B needs a Hugging Face token with access to `meta-llama/Meta-Llama-3-8B`; with one, it can run in about 30 minutes.

## Exemplar B200 suite on 64 GPUs (nemo 26.08.01)

All eight Exemplar B200 workloads that fit on 64 GPUs ran to completion on 2026-12-25 and 2026-12-26, with no new Xid errors. GPT-OSS 120B reaches 96.7–98.0% of NVIDIA’s B200 number, and Llama 3.1 70B NVFP4 matches NVIDIA’s GB200 number.

| Workload | Config (64 GPUs) | Step (s, mean) | tok/s/GPU | Reference | vs reference |
| --- | --- | --: | --: | --- | --: |
| GPT-OSS 120B BF16 | EP8, MBS4, GBS 1280, seq 4096 | 6.16–6.24 | 13,120–13,303 (2 runs) | B200 26.04.01: 13,568 | 96.7–98.0% |
| Llama 3.1 70B NVFP4 | TP2, PP4, VP5, MBS1, GBS 256, seq 8192 | 6.73 | 4,866 | GB200 26.04.01: 4,864 | 100% |
| Llama 3.1 70B FP8 (current scaling) | FSDP, MBS1, GBS 256, seq 8192 | 8.79 | 3,730 | GB200 26.04.01: 4,224 | 88% |
| Qwen3 30B-A3B FP8-MX | EP8, MBS4, GBS 4096, seq 4096 | 7.17 | 36,565 | B200 26.04.01: 27,136; GB200 26.08.01: 40,960 | 135% / 89% |
| Qwen3 30B-A3B BF16 | EP8, MBS4, GBS 4096, seq 4096 | 9.90 | 26,479 | none published for B200 | — |
| Nemotron 3 Super BF16 | EP8, MBS1, GBS 512, seq 8192 | 11.15 | 5,879 | none published for B200 | — |
| Nemotron 3.5 Lightning FP8-MX | EP8, MBS2, GBS 4096, seq 8192 | 18.27 | 28,691 | GB200 26.08.01 (8 GPUs): 30,720 | 93% |
| Nemotron 3.5 Lightning BF16 | EP8, MBS2, GBS 4096, seq 8192 | 20.72 | 25,303 | none published | — |

Configs match the Exemplar README and were confirmed from each rank-0 log. Each run exported its 26.08.01 B200 recipe’s own env vars (cuDNN LayerNorm off for Qwen3, GPT-OSS and Super; on for Lightning), 50 steps, SHARP on, mean over steps 5–50. All six use EP8 inside one node, so the missing `nvidia_peermem` does not affect them.

- GPT-OSS tuning: the recipe default (alltoall dispatcher, SHARP on) is fastest. HybridEP inside the node dropped it to 12,474 tok/s/GPU (91.9%); SHARP off gave 13,181 (97.2%), within run-to-run spread. About 7 of 46 steps run 0.5–1.3 s slow with or without SHARP.
- GB200 runs about 10% faster than B200 per GPU, so 88–93% of a GB200 number is in line with B200 hardware.
- Llama 3.1 70B used a read-only HF token for the gated config; our workflow’s NullTokenizer vocab was set to Llama’s 128,256.
- Qwen3 BF16’s mean includes two slow steps (12.7 s and 18.7 s); its median is 9.55 s.
- The earlier johnson\_dev B200 runs: Qwen3 30B (1 node, nemo 26.02) about 9,400 (BF16) and 6,700 (FP8-MX) tok/s/GPU; Llama 70B FP8 on 64 GPUs 1,589.7 TFLOP/s/GPU, about 3,550 tok/s/GPU. 26.08.01 is faster on all three.
- Not run: Qwen3 235B and Llama 3.1 405B need 256+ GPUs; DeepSeek V3 and DeepSeek V4 Flash need 128+.
- The official Exemplar harness (Slurm, or K8s with nvcre and the KAI scheduler) was not used; these runs used the same container and recipes through our Argo workflow.

## Cluster health and NCCL

All 8 GPU nodes pass the hardware checks, and tuned NCCL reaches the expected bandwidth.

- **Hardware:** 8/8 GPUs per node, 144/144 NVLinks, 8/8 400G IB ports, no uncorrected ECC errors. gcngz GPU 4 has 11.4M lifetime corrected errors and 2 remapped rows, with no new errors; DCGM level 3 passed.
- **NCCL all\_reduce, 8 GiB, NCCL 2.32.6:** 8-node Ring 381 GB/s, 2-node pairs 380 GB/s each, SHARP 545–549 GB/s.
- **Required NCCL settings:** `NCCL_IB_QPS_PER_CONNECTION=2` and `NCCL_IB_AR_THRESHOLD=0`. Without them, Ring drops to 305–312 GB/s.
- **NVLS:** forced NVLSTree failed twice; the second attempt logged Xid 94/137 on 7 nodes at 03:31 UTC. No Xids since.
- **RDMA networks:** the `rdma-ib-net-*` NADs request `nvidia.com/rdma_ib`, which the nodes do not expose. Jobs use `rdma/infiniband` with no network annotation.
- **Old NCCL images:** the `gerber` image (NCCL 2.25.1) hangs on driver 615.71.10, so `find_stragglers_k8s.py` does not work here as is.

## Method and logs

Every run used the Argo workflow from Megatron-Bridge PR #1 (`scripts/performance/k8s/`), generalised to take the model family, container and extra recipe arguments.

- **Launch:** `launch.sh` with `perf_env=1` (manual GC, NUMA binding), one pod per node with 8 GPUs and `rdma/infiniband`, `NCCL_NVLS_ENABLE=0`.
- **Data and size:** mock data, NullTokenizer, 60 steps, recipe defaults for parallelism and global batch size (GBS 512 per node for Nano and Qwen3, 1,280 for GPT-OSS, 512 for Super).
- **Metric:** tokens/s/GPU = GBS × sequence length / mean step time / GPUs, from the last rank’s log. In PR #1 the step lines appear on the last node, not rank 0 as its README says.
- **Logs, scripts and raw results:** `tests/b200/gpu-dp-2w44b/` in this repo (copy also at `~/nccl-stragglers/20261224-gpu-dp-2w44b/` on gpu-dp-2w44b-6k8xp).
- **Reference:** [Megatron-Bridge performance summary archive](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docs/performance-summary-archive.md#model-nemotron_3_nano-3).

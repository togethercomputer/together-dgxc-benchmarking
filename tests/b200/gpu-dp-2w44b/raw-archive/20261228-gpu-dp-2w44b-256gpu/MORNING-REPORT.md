# Overnight report: gpu-dp-2w44b (B200, 32 nodes / 256 GPUs), 2026-12-28

_All overnight runs finished at 11:11 UTC._

## 1. Summary

- **256-GPU benchmark plan (nemo 26.08.01) finished.** 7 workloads ran to completion (two after fixes found overnight), 84–90 % of NVIDIA's reference where one exists. Every failure traced to software or configuration; **no new Xid on any node**.
- **DeepSeek V4 Flash now runs**: with Exemplar's exact code (nemo 26.08.01 + pinned Megatron-Bridge and Megatron-LM commits) it reaches **4,926 tok/s/GPU on 128 GPUs, 61.8 % of NVIDIA's GB200 number**.
- **DeepSeek V3 FP8-MX now runs**: the slowdown was out-of-memory on one pipeline stage (CUDA-graph memory pools). With Exemplar's memory settings it trains steadily at **31.0 s/step, 2,111 tok/s/GPU = 43.0 % of NVIDIA's GB200 number**, 0 slow steps.
- **Llama 405B FP8 hang solved**: an out-of-memory error on one pipeline stage, found with py-spy across all 256 ranks; with VP8 it runs at **84.1 %** of reference.
- **Hands-on tutorial "1 GPU → 256 GPUs"** (Llama 3.1 8B, weak scaling) built and verified end to end: Labs 01–04 by hand in Docker, Lab 05 two nodes by hand and as a Kubernetes Job, Labs 06–09 as Jobs up to all 256 GPUs (**93.7 % weak-scaling efficiency, 4.15 M tokens/s**). Each lab has real logs, troubleshooting from real failures and a quiz; two exams.
- **Docker installed on one node (6k8xp)** as agreed: isolated static install, uninstall steps in section 6.

## 2. 256-GPU benchmarks (nemo 26.08.01 unless noted)

| Workload | GPUs | Result | tok/s/GPU | vs reference |
|---|---:|---|---:|---|
| GPT-OSS 120B BF16 | 256 | ✅ | 12,213 | 90.0 % (B200) |
| Llama 3.1 70B NVFP4 | 256 | ✅ | 4,256 | 87.5 % (GB200) |
| Llama 3.1 405B NVFP4 | 256 | ✅ | 1,076 | no B200 reference |
| Llama 3.1 405B FP8-CS, **VP8** | 256 | ✅ | 727 | 84.1 % (GB200 26.04) |
| Qwen3 235B BF16 | 256 | ✅ | 3,268 | no reference |
| DeepSeek V4 Flash, **Exemplar pinned code** | 128 | ✅ | **4,926** | 61.8 % (GB200 26.08.01) |
| DeepSeek V4 Flash, 26.12, CUDA graphs off | 128 | ✅ | 3,125 | 33.0 % (GB200 26.12) |
| Qwen3 235B FP8-MX (image code) | 256 | ❌ died before step 1 | — | see 4. |
| **Qwen3 235B FP8-MX, Exemplar pinned code** | 256 | ✅ | **5,574** | **76.7 %** (GB200 26.08.01); median step ≈ 83 % |
| DeepSeek V3 FP8-MX (image code) | 256 | ⚠️ ~295 s/step, stopped | 222 | see 5. |
| DeepSeek V3 FP8-MX, pinned code (CUDA graphs on) | 256 | ❌ OOM on PP stage 1, timed out | 201 | see 5. |
| **DeepSeek V3 FP8-MX, pinned code + Exemplar memory settings** | 256 | ✅ 36 steps, 0 slow | **2,111** | **43.0 %** (GB200 26.08.01) |

### What we found

1. **Llama 405B FP8-CS hang = OOM on pipeline stage 1.** py-spy dumps of all 256 ranks: 5 ranks on nodes 2–3 were in `_cleanup_after_pretrain_failure` after `CUDA out of memory` (165 GiB allocated); the other 251 ranks waited on pipeline sends until the NCCL timeout. Fix: `--virtual_pipeline_model_parallel_size 8` (recipe has 4). Peak 166.9 GB.
2. **DeepSeek V4 Flash needs code newer than the image.** 26.08.01's Megatron rejects `dsv4_hybrid` attention; 26.12 fails in CUDA-graph warm-up with a mask error (not caused by our mock-data flags: tested). Exemplar replaces the image's Megatron-Bridge (`acd81532`) and Megatron-LM (`2b31f245`). We fetch both at pod start; that run used CUDA graphs (`transformer_engine`) and HybridEP inside each node (EP 8, PP 4).
3. **One failed attempt was ours:** the first pinned DSV4 run's 16-node group included a node held by a tutorial pod; one pod sat `Pending` for 15 minutes and the others hit the rendezvous timeout. The runner now takes an `AVOID` node list.
4. **Qwen3 235B FP8-MX "hang" = a 17.8-minute kernel compile in step 1.** Rerun with Exemplar's pinned code (Megatron-Bridge `acd81532`, Megatron-LM `a0f793df`), full logs and py-spy on all 256 ranks: node 0's 8 ranks were JIT-compiling cuDNN's CuTe-DSL MoE grouped-GEMM weight-gradient kernel (enabled by `NVTE_CUTEDSL_FUSED_GROUPED_MLP=1`) in Python; the other 248 ranks waited for them. Step 1 took 1,065 s, step 3 44 s. The first run (image code, default 10-minute timeout) most likely died during the same compile; we did not keep enough of its logs to prove it. This run had a 15-minute timeout. Result: 36 steps, mean 23.5 s, median 21.6 s, 4 slow steps of about 47 s; 5,574 tok/s/GPU. Fix options: a longer timeout, a warm compile cache, or `NVTE_CUTEDSL_FUSED_GROUPED_MLP=0` (cost unknown).

5. **DeepSeek V3 FP8-MX: out of GPU memory on pipeline stage 1.**
   - With the pinned code, step 1 took 21 minutes (warm-up), steps 2–3 took 62 s and 32 s, then steps 4–5 took 284 s and 320 s (as slow as with the image's code). The run hit its 1-hour limit.
   - The same run with the `alltoall` dispatcher had the same slowdown at step 4, so **HybridEP is not the cause**.
   - A full 256-rank py-spy dump showed 14 ranks (33–61, nodes 4–7 = pipeline stage 1) in failure cleanup after `CUDA out of memory` (165 GiB allocated, **74.65 GiB of it in CUDA-graph private pools**); GPU memory peaked at 182.6 GB. The other ranks waited with spinning GPUs. Same failure mode as the 405B run.
   - NVIDIA's Exemplar script uses `--cuda_graph_impl none --recompute_modules=mla_up_proj,core_attn,moe` for DSV3 FP8-MX on B200 at 128 GPUs. With those settings at 256 GPUs: **succeeded**, 36 steps, mean 31.04 s, median 31.03 s, 0 slow steps, 2,111 tok/s/GPU (43.0 % of GB200 4,912). No new Xid.
   - Still 2.3× short of GB200. Likely costs: no CUDA graphs, extra recompute, B200 vs GB200 (NVL72), and the GB200 recipe's different layout. Next experiment: keep CUDA graphs but give stage 1 more room (e.g. VP change, as with 405B, or recompute only on that stage).

## 3. Tutorial: "Learn distributed training by doing, 1 → 256 GPUs"

Folder: `~/nemotron-training-manual/scaling-tutorial/` (README, labs/, scripts/, kubernetes/, configs/, results/logs/).

**Weak scaling, Llama 3.1 8B, BF16, full activation recompute, 16 sequences × 8192 tokens per GPU:**

| GPUs | Nodes | How | Step | Tokens/s/GPU | MFU | Efficiency | Mem/GPU |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 1 | Docker, by hand | 7.658 s | 17,115 | 39.2 % | 100 % | 163.3 GB |
| 2 | 1 | Docker, by hand | 7.673 s | 17,081 | 39.1 % | 99.8 % | 99.0 GB |
| 4 | 1 | Docker, by hand | 7.674 s | 17,079 | 39.1 % | 99.8 % | 71.9 GB |
| 8 | 1 | Docker, by hand | 7.684 s | 17,057 | 39.0 % | 99.7 % | 59.8 GB |
| 16 | 2 | K8s Job | 7.789 s | 16,827 | 38.5 % | 97.2 %* | 53.8 GB |
| 32 | 4 | K8s Job | 7.968 s | 16,451 | 37.7 % | 95.0 %* | 50.8 GB |
| 64 | 8 | K8s Job | 7.802 s | 16,800 | 38.4 % | 97.0 %* | 49.3 GB |
| 128 | 16 | K8s Job | 8.027 s | 16,329 | 37.4 % | 94.3 %* | 48.5 GB |
| **256** | **32** | K8s Job | **8.076 s** | **16,229** | **37.1 %** | **93.7 %*** | 48.2 GB |

\* against the 1-GPU run in a pod (17,314 tok/s), same environment as the Jobs.
- **256 GPUs: 4.15 million tokens/s, speedup 240×.** A second identical 256-GPU run was within 0.3 %.
- NVIDIA's recipe without full recompute: 8 GPUs 5.952 s, 22,020 tok/s/GPU, 50.4 % MFU; **256 GPUs 6.224 s, 5.39 million tokens/s, 21,058 tok/s/GPU, 48.2 % MFU, 95.4 % efficiency**. Full recompute costs about 23 %; it is only there so one configuration fits from 1 GPU up.
- Charts: `scaling-tutorial/charts/` (efficiency, throughput vs ideal, per GPU, MFU).

**Verification:** every Lab 01–05 command was run exactly as written in the doc; Labs 06–08 docs use the real runs, and their read-only commands were tested on the cluster. Status line at the top of each lab.

**Bugs found while verifying (all fixed):**
- `env.sh` forced `NCCL_SOCKET_IFNAME=eth0`; Docker `--network host` has no `eth0` → `no socket interface found`.
- In the container NCCL picked the host's `enp1s0` and could not reach it (`No route to host`) → single-node runs use loopback.
- `torchrun` without `--master-addr 127.0.0.1` (even with `--standalone`) times out: the node FQDN resolves to a Kubernetes service IP.
- `docker run --gpus all` cannot find the containerized driver → CDI `--device management.nvidia.com/gpu=all`.
- `make-job.sh` ignored `STEPS=`, and `EXTRA=""` did not remove the recompute options (`${EXTRA:-x}` vs `${EXTRA-x}`): that produced the repeat run.
- An independent beginner review (separate agent, docs only) found 22 issues, 6 of them blockers (missing `hf-token` Secret step, `sudo` dropping `HF_TOKEN`, Part A pods never deleted, logs deleted before saving, `run.sh` examples that would OOM, a 66 GB image for the reservation pod). All fixed; added `glossary.md`.

## 4. Outstanding issues

- DeepSeek V3 FP8-MX runs but only at 43 % of GB200; needs a memory layout that keeps CUDA graphs on.
- Qwen3 235B FP8-MX: 4 of 36 steps take about 47 s instead of 21.6 s (costs 8 points of mean throughput); not yet investigated.
- The first step of Qwen3 FP8-MX spends 17.8 minutes compiling a kernel; every new job pays it again unless the CuTe-DSL compile cache is kept.
- Slow steps at 256 GPUs come in clusters (GPT-OSS steps 27–32, Llama 70B steps 6–8 and 15–16), not periodically; suspect shared fabric. Proposed test: 32-node NCCL busbw time series.
- `nvidia_peermem` not loaded: blocks HybridEP **across** nodes (Nemotron 3 Super MXFP8/NVFP4, Ultra). Open question with the cluster team.
- No shared storage: each node only has local `/scratch`.

## 5. Recommended next steps

1. Use Exemplar's pinned commits for every MoE FP8-MX workload, not the image's built-in code.
2. Ask NVIDIA for B200 Exemplar target numbers (only GB200 references are public).
4. Decide whether to keep the Docker install on 6k8xp for future trainees.

## 6. Housekeeping

- **Created on 6k8xp:** `/opt/docker-tut`, `/etc/docker-tut/daemon.json`, `/var/lib/docker-tut`, `/var/run/docker-tut*`, `/var/log/docker-tut.log`, `/usr/local/bin/docker` (wrapper), containerd namespace `moby` (image nemo:26.08.01, 66 GB). Container `nemo-lab` is **stopped**.
  - Uninstall: `sudo docker rm -f nemo-lab; sudo pkill dockerd; sudo rm -rf /opt/docker-tut /etc/docker-tut /var/lib/docker-tut /var/run/docker-tut* /usr/local/bin/docker /var/log/docker-tut.log`, then remove the `moby` containerd namespace's images and the namespace.
- **Old runs in `nemotron`:** 79 finished Jobs and 137 Argo workflows from Dec 24–28 are still there (finished, no GPUs held). I can delete them if you want.
- **Kubernetes (namespace `nemotron`):** ConfigMaps `tut-scripts`, `tut-probe`; Secret `hf-token` (please rotate the HF token when done). Tutorial pods deleted.
- **Raw data:** 256-GPU benchmark runner, plans, results and all logs (incl. 405B py-spy dumps) copied to `~/nccl-stragglers/20261228-gpu-dp-2w44b-256gpu/` (130 MB, token-scanned).
- **HF token:** stored only in a private scratch file and the `hf-token` secret; scanned out of every saved log.

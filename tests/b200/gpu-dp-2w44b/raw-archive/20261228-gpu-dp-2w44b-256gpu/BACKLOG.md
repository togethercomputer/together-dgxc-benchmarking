# Overnight backlog (2026-12-28)

Status: [ ] todo, [~] running, [x] done, [!] blocked

1. [x] DeepSeek V4 Flash on 128 GPUs:
   - 26.12 + `--cuda_graph_impl none`: 3,125 tok/s/GPU (33 % of GB200 26.12 ref).
   - **Exemplar pinned commits** (nemo 26.08.01 + Megatron-Bridge `acd81532` + Megatron-LM `2b31f245`, fetched at pod start): **4,926 tok/s/GPU, 61.8 % of GB200 26.08.01 ref (7,968)**, 36 steps, mean 13.30 s, median 13.18 s.
   - First pinned attempt failed only because one of its 16 nodes was held by a tutorial pod (pod Pending 15 min -> rendezvous timeout). Runner copy `runner256_avoid.py` now takes `AVOID=node,...`.
2. [x] Labs 01-04 rewritten for **Docker by hand** (static Docker 29.10.2 on 6k8xp, CDI GPUs, hold pod) and verified verbatim: 1/2/4/8 GPUs + 8-GPU recipe default.
   - Two Docker-only bugs found and fixed: NCCL_SOCKET_IFNAME=eth0 (no eth0 on host) and NCCL picking enp1s0 inside the container (No route to host) -> loopback for single-node.
3. [x] Lab 05 (2 nodes) manual (Part A) + Kubernetes Job (Part B) verified; Part B result filled in.
4. [x] Labs 06-08 written (4/8/16 nodes, Job only) from real runs; commands tested read-only; Exam 2 in Lab 07.
   - Bug fixed: `make-job.sh` ignored `STEPS=` (escaped variable).
5. [x] Lab 09: 256 GPUs 8.076 s, 4.15 M tok/s, 93.7 % efficiency; repeat run within 0.3 %; recipe default 256 GPUs 5.39 M tok/s, 48.2 % MFU. Lab 09 + final exam written. Bug fixed: `EXTRA=""` ignored in make-job.sh.
6. [x] Independent beginner review: 22 findings (6 blockers), all fixed; glossary.md added.
7. [x] Charts drawn (charts/*.png), embedded in Lab 09.
8. [x] Qwen3 235B FP8-MX with pinned code: 5,574 tok/s/GPU (76.7 %). Earlier "hang" = 17.8-min CuTe-DSL kernel JIT on node 0 in step 1 (py-spy), beyond the old 10-min timeout. Open: 4 slow steps (~47 s).
9. [x] DeepSeek V3 FP8-MX: OOM on PP stage 1 (74.65 GiB in CUDA-graph pools), not HybridEP. With --cuda_graph_impl none --recompute_modules=mla_up_proj,core_attn,moe: 2,111 tok/s/GPU (43.0%), 0 slow steps. Follow-up: keep CUDA graphs with a different memory layout.
10. [ ] 256-GPU slow steps: clustered, not periodic -> suspect fabric contention. Test: 32-node NCCL busbw time series.
11. [x] DSV4 pinned run used `cuda_graph_impl: transformer_engine` and `moe_flex_dispatcher_backend: hybridep` (EP 8, PP 4): full Exemplar config; in-node HybridEP works with these commits.
12. [ ] Beginner manual chapters (Llama 70B NVFP4 walkthrough).
13. [ ] Morning report (draft in MORNING-REPORT.md).

# gpu-dp-2w44b B200 测试归档（2026-12-24 ~ 12-26）

在线报告：https://claude.ai/artifact/NaJ8qjcgQWdaSRu58QfLzz
报告：worklog/2026-12-24_gpu-dp-2w44b_b200_benchmark_report.md（在线版 rev 17 导出）

目录：
- run1-summary.txt, run2-pytorch-untuned/, run3-pytorch-tuned/, gerber-ncclnew-summary.txt  : 8 节点 NCCL 测试
- nemotron/                     : Megatron-Bridge PR #1 复现（Nemotron 3 Nano perf_env=0/1）
- benchmarks/                   : 12 小时 benchmark（Nano/GPT-OSS/Qwen3/Super、cuDNN LN、peermem 调查）
- benchmarks/exemplar-2608/     : Exemplar B200 套件 64 卡（nemo 26.08.01，含 Llama 70B、GPT-OSS 调优）
- 会话原始 scratchpad 只保留在 gpu-dp-2w44b-6k8xp:~/nccl-stragglers/20261224-gpu-dp-2w44b/raw-scratchpad/（未提交，与本目录内容大部分重复）

复跑：KUBECONFIG=~/.kube/config WF_FILE=bench_workflow_hf.yaml PLAN=<plan.tsv> python3 -u runner.py <out.jsonl>
（runner 和 workflow 在 benchmarks/exemplar-2608/；需要 HF token 的 recipe 依赖 nemotron namespace 里的 hf-token secret）

- benchmarks-256gpu/            : 2026-12-27~28 扩到 32 节点 / 256 卡后的 rebenchmark（plans、results、日志、py-spy 调试记录、runner）；报告：worklog/2026-12-28_gpu-dp-2w44b_b200_256gpu_report.md

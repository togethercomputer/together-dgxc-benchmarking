# gpu-dp-2w44b B200 测试归档（2026-12-24 ~ 12-26）

在线报告：https://claude.ai/artifact/NaJ8qjcgQWdaSRu58QfLzz
本地报告副本：REPORT-gpu-dp-2w44b-B200-benchmark-report.md（rev 17 导出）

目录：
- run1-summary.txt, run2-pytorch-untuned/, run3-pytorch-tuned/, gerber-ncclnew-summary.txt  : 8 节点 NCCL 测试
- nemotron/                     : Megatron-Bridge PR #1 复现（Nemotron 3 Nano perf_env=0/1）
- benchmarks/                   : 12 小时 benchmark（Nano/GPT-OSS/Qwen3/Super、cuDNN LN、peermem 调查）
- benchmarks/exemplar-2608/     : Exemplar B200 套件 64 卡（nemo 26.08.01，含 Llama 70B、GPT-OSS 调优）
- raw-scratchpad/               : 会话中所有原始文件（脚本、plan、日志、results*.jsonl），不含 token 和 kubeconfig

复跑：KUBECONFIG=~/.kube/config WF_FILE=bench_workflow_hf.yaml PLAN=<plan.tsv> python3 -u runner.py <out.jsonl>
（runner 在 raw-scratchpad/nemo/bench/；需要 HF token 的 recipe 依赖 nemotron namespace 里的 hf-token secret）

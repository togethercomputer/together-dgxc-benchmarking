cd <scratch>/scratchpad/nemo/bench
export KUBECONFIG=<scratch>/scratchpad/kubeconfig-ip FULL_LOGS=1 WF_FILE=bench_workflow_hf.yaml PLAN=plan_dmabuf.tsv
python3 -u runner256_avoid.py results_dmabuf.jsonl > round_dmabuf.log 2>&1
grep -E "RESULT|XID|DONE" round_dmabuf.log | cut -c1-500

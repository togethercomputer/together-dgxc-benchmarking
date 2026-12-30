cd <scratch>/scratchpad/nemo/bench
while pgrep -f "runner256.py results_256.jsonl" >/dev/null; do sleep 60; done
echo "retry start $(date -u)"
FULL_LOGS=1 KUBECONFIG=<scratch>/scratchpad/kubeconfig-ip WF_FILE=bench_workflow_hf.yaml PLAN=plan256_retry.tsv python3 -u runner256.py results_256_retry.jsonl > round256_retry.log 2>&1
grep -E "RESULT|XID|DONE" round256_retry.log | cut -c1-330

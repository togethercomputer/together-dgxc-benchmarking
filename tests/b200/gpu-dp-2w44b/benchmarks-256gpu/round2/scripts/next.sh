cd "$WORK"
export KUBECONFIG=$HOME/.kube/config FULL_LOGS=1 WF_FILE=bench_workflow_hf.yaml PLAN=plan_next.tsv
python3 -u runner256_avoid.py results_next.jsonl > round_next.log 2>&1
grep -E "RESULT|XID|DONE" round_next.log | cut -c1-500

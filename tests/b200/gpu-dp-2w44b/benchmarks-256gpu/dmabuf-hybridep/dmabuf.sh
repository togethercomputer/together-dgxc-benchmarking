# Run from the runner's working folder ($WORK), with runner256_avoid.py and bench_workflow_hf.yaml from ../scripts/
cd "$WORK"
export KUBECONFIG=$HOME/.kube/config FULL_LOGS=1 WF_FILE=bench_workflow_hf.yaml PLAN=plan_dmabuf.tsv
python3 -u runner256_avoid.py results_dmabuf.jsonl > round_dmabuf.log 2>&1
grep -E "RESULT|XID|DONE" round_dmabuf.log | cut -c1-500

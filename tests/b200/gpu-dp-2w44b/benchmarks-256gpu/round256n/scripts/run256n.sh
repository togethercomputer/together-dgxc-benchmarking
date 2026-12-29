cd $WORK
export KUBECONFIG=$HOME/.kube/config FULL_LOGS=1 WF_FILE=bench_workflow_hf.yaml
PLAN=plan256n.tsv python3 -u runner_half.py results256n.jsonl > round256n.log 2>&1
grep -hE "RESULT|XID new|DONE" round256n.log | cut -c1-400

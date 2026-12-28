cd $WORK/nemo/bench
export KUBECONFIG=$HOME/.kube/config FULL_LOGS=1
true
WF_FILE=bench_workflow_hf.yaml PLAN=plan_fix6.tsv python3 -u runner256.py results_fix.jsonl > round_fix6.log 2>&1
grep -hE "RESULT|XID|DONE" round_fix6.log | cut -c1-400

S=<scratch>/scratchpad
export KUBECONFIG=$S/kubeconfig-ip
cd $S/nemo/bench
FULL_LOGS=1 WF_FILE=bench_workflow_hf.yaml PLAN=plan_next4.tsv python3 -u runner_half.py results_next4.jsonl > round_next4.log 2>&1
grep -hE "START|RESULT|XID|DONE" round_next4.log | cut -c1-400
echo "CHAIN DONE $(date -u +%T)"

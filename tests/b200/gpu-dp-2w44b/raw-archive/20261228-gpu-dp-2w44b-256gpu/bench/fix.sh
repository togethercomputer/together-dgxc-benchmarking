cd <scratch>/scratchpad/nemo/bench
export KUBECONFIG=<scratch>/scratchpad/kubeconfig-ip FULL_LOGS=1
WF_FILE=bench_workflow_hf.yaml PLAN=plan_fix1.tsv python3 -u runner256.py results_fix.jsonl > round_fix1.log 2>&1
WF_FILE=bench_workflow_nodata.yaml PLAN=plan_fix2.tsv python3 -u runner256.py results_fix.jsonl > round_fix2.log 2>&1
grep -hE "RESULT|XID|DONE" round_fix1.log round_fix2.log | cut -c1-400

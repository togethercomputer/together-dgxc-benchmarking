cd <scratch>/scratchpad/nemo/bench
export KUBECONFIG=<scratch>/scratchpad/kubeconfig-ip FULL_LOGS=1
while pgrep -f "driver.sh weak 16" >/dev/null; do sleep 20; done
AVOID=gpu-dp-2w44b-6k8xp,gpu-dp-2w44b-gt6rq,gpu-dp-2w44b-rz5zf WF_FILE=bench_workflow_nodata.yaml PLAN=plan_fix4.tsv python3 -u runner256_avoid.py results_fix.jsonl > round_fix5.log 2>&1
grep -hE "RESULT|XID|DONE" round_fix5.log | cut -c1-400

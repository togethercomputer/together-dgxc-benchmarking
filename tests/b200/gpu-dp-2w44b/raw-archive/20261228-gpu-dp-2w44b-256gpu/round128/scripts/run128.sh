cd $WORK
export KUBECONFIG=$HOME/.kube/config FULL_LOGS=1 WF_FILE=bench_workflow_hf.yaml
AVOID=gpu-dp-2w44b-gt6rq,gpu-dp-2w44b-htxbt,gpu-dp-2w44b-k2tgt,gpu-dp-2w44b-kvtwm,gpu-dp-2w44b-kwkfm,gpu-dp-2w44b-kzmg9,gpu-dp-2w44b-l9pb5,gpu-dp-2w44b-mkg22,gpu-dp-2w44b-q7qhp,gpu-dp-2w44b-rjr8l,gpu-dp-2w44b-rz5zf,gpu-dp-2w44b-sj8d5,gpu-dp-2w44b-sjv82,gpu-dp-2w44b-sq7l5,gpu-dp-2w44b-xr7nz,gpu-dp-2w44b-xv577 PLAN=plan128_a.tsv python3 -u runner_half.py results128_a.jsonl > round128_a.log 2>&1 &
sleep 20
AVOID=gpu-dp-2w44b-2m968,gpu-dp-2w44b-4s7m6,gpu-dp-2w44b-4vcnf,gpu-dp-2w44b-69rm5,gpu-dp-2w44b-6bk25,gpu-dp-2w44b-6k8xp,gpu-dp-2w44b-7khdr,gpu-dp-2w44b-8hppn,gpu-dp-2w44b-9ptgr,gpu-dp-2w44b-9s8ts,gpu-dp-2w44b-b49g7,gpu-dp-2w44b-bdvgv,gpu-dp-2w44b-bzfw6,gpu-dp-2w44b-ft7gd,gpu-dp-2w44b-gcngz,gpu-dp-2w44b-gs7rh PLAN=plan128_b.tsv python3 -u runner_half.py results128_b.jsonl > round128_b.log 2>&1 &
wait
grep -hE "RESULT|XID new|DONE" round128_a.log round128_b.log | cut -c1-400

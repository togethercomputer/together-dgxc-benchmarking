export KUBECONFIG=$WORK/kubeconfig-ip
cd $WORK/a2a
kubectl create configmap a2a-bench -n nccl-test --from-file=a2a.py --from-file=phases.sh --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f job.yaml
echo "A2A START $(date -u +%T)"
for i in $(seq 1 150); do s=$(kubectl get job a2a -n nccl-test -o jsonpath='{.status.succeeded}/{.status.failed}'); case "$s" in 32/*|*/[1-9]*) break;; esac; sleep 20; done
echo "A2A END $(date -u +%T) status=$s"
mkdir -p logs; for p in $(kubectl get pods -n nccl-test -l job-name=a2a -o name); do kubectl logs -n nccl-test $p > logs/${p#pod/}.log 2>&1; done
grep -h "^RESULT" logs/*.log | sort -k2,2 -k4 > results.txt; grep -h "PHASE" logs/*.log | awk '{print $2,$4}' | sort | uniq -c
kubectl delete job a2a -n nccl-test --wait=true; kubectl delete svc a2a -n nccl-test
cd $WORK/nemo/bench; export FULL_LOGS=1 WF_FILE=bench_workflow_hf.yaml
PLAN=plan_b200ref.tsv python3 -u runner_half.py results_b200ref.jsonl > round_b200ref.log 2>&1
grep -hE "RESULT|XID new|DONE" round_b200ref.log | cut -c1-400
echo "CHAIN DONE $(date -u +%T)"

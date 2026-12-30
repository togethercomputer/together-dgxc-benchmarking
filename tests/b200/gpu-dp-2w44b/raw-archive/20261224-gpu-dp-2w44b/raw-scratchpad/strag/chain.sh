D=$(dirname "$0")
echo "waiting for first job: $(date)"
for i in $(seq 1 420); do s=$(kubectl get job nccl -n nccl-test -o jsonpath='{.status.succeeded}/{.status.conditions[*].type}' 2>/dev/null); case "$s" in 8/*|*Complete*|*Failed*) break;; esac; sleep 5; done
echo "first job: $s $(date)"
case "$s" in 8/*|*Complete*|*Failed*) ;; *) echo "first job never finished; not starting"; exit 1;; esac
for i in $(seq 1 24); do [ "$(kubectl get pods -n nccl-test -l job-name=nccl --no-headers 2>/dev/null | grep -cE 'Running|Terminating|ContainerCreating')" = 0 ] && break; sleep 5; done
echo "=== PAIR SWEEP $(date)"; python3 -u $D/run.py
for i in $(seq 1 24); do [ "$(kubectl get pods -n nccl-test -l app=nccl-strag --no-headers 2>/dev/null | wc -l)" = 0 ] && break; sleep 5; done
echo "=== FULL 8-NODE RING $(date)"; python3 -u $D/run.py --full
L=$(ls -td ~/nccl-stragglers/*/ | head -1); grep -hE "Avg bus|Out of bounds|^ *8589934592|#wrong" $L/*.log
echo "=== POST: corrected/uncorrected ECC, Xid $(date)"
kubectl get pods -n gpu-operator --no-headers -o custom-columns=P:.metadata.name,N:.spec.nodeName | grep nvidia-gpu-driver | while read p n; do echo "$n $(kubectl exec -n gpu-operator $p -c nvidia-driver-ctr -- sh -c 'nvidia-smi --query-gpu=ecc.errors.corrected.volatile.total,ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total --format=csv,noheader | tr "\n" ";"; echo " xid=$(dmesg | grep -c "NVRM: Xid")"' </dev/null)"; done
echo "CHAIN DONE $(date)"

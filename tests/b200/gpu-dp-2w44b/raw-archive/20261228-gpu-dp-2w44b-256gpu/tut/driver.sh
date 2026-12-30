#!/bin/bash
# Runs multi-node tutorial jobs one after another: driver.sh SERIES N [N...]
#   SERIES=weak   (full recompute)   or   SERIES=recipe (recipe default, no recompute)
set -u
S=<scratch>/scratchpad
export KUBECONFIG=$S/kubeconfig-ip
T=/home/johnson/nemotron-training-manual/scaling-tutorial; OUT=$S/tut/mn; mkdir -p $OUT
SERIES=$1; shift
kubectl create configmap -n nemotron tut-scripts --from-file=$T/scripts/run.sh --from-file=$T/scripts/env.sh --from-file=$T/scripts/collect_metrics.py --dry-run=client -o yaml | kubectl apply -f - >/dev/null
for N in "$@"; do
  NAME=tut-l8b-$SERIES-${N}n
  if [ "$SERIES" = recipe ]; then EXTRA="" bash $T/kubernetes/make-job.sh $N $NAME > $OUT/$NAME.yaml; else bash $T/kubernetes/make-job.sh $N $NAME > $OUT/$NAME.yaml; fi
  echo "$(date -u +%T) START $NAME"
  kubectl apply -f $OUT/$NAME.yaml >/dev/null
  for i in $(seq 1 360); do
    st=$(kubectl get job -n nemotron $NAME -o jsonpath='{.status.conditions[?(@.status=="True")].type}' 2>/dev/null)
    [ -n "$st" ] && break; sleep 10
  done
  echo "$(date -u +%T) $NAME status=$st"
  for idx in $(seq 0 $((N-1))); do
    p=$(kubectl get pods -n nemotron -l batch.kubernetes.io/job-name=$NAME,batch.kubernetes.io/job-completion-index=$idx -o name | head -1)
    kubectl logs -n nemotron $p --tail=-1 2>/dev/null | grep -av "NCCL INFO" > $OUT/$NAME.node$idx.log
  done
  kubectl get pods -n nemotron -l batch.kubernetes.io/job-name=$NAME -o custom-columns=I:.metadata.annotations.batch\\.kubernetes\\.io/job-completion-index,NODE:.spec.nodeName --no-headers > $OUT/$NAME.nodes
  python3 $T/scripts/collect_metrics.py $OUT/$NAME.node0.log $OUT/$NAME.node$((N-1)).log --gpus $((N*8)) 2>&1 | tail -1 | sed "s/^/RESULT $NAME /"
  kubectl delete job -n nemotron $NAME --wait=true >/dev/null 2>&1; kubectl delete svc -n nemotron $NAME >/dev/null 2>&1
done

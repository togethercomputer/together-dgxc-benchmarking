I=$JOB_COMPLETION_INDEX
phase(){ # tag nnodes noderank master port env...
 tag=$1 nn=$2 nr=$3 m=$4 port=$5; shift 5
 until getent hosts nccl32-$m.nccl32 >/dev/null; do sleep 1; done
 env TAG=$tag NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,TUNING,COLL NCCL_DEBUG_FILE=/tmp/$tag.%p "$@" timeout -k 10 300 torchrun --nnodes=$nn --nproc_per_node=8 --node_rank=$nr --master_addr=nccl32-$m.nccl32 --master_port=$port /w/bench.py 2>&1 | grep -vE "OMP_NUM|^\*+$" | tail -20
 echo "PHASE $tag node=$NODE_NAME rc=${PIPESTATUS[0]}"
 if [ $nr = 0 ]; then echo "ALGOS $tag:"; cat /tmp/$tag.* | grep -oE "Algo [A-Za-z_0-9]+ proto [A-Za-z]+" | sort | uniq -c | sort -rn | head -4; echo "SHARPLOG $tag conns=$(cat /tmp/$tag.* | grep -ciE 'via COLLNET')"; fi
}
T="NCCL_IB_QPS_PER_CONNECTION=2 NCCL_IB_AR_THRESHOLD=0"
phase pair 2 $((I%2)) $((I/2*2)) 29501 $T NCCL_COLLNET_ENABLE=0 NCCL_ALGO=Ring
phase ring32 32 $I 0 29502 $T NCCL_COLLNET_ENABLE=0 NCCL_ALGO=Ring
phase sharp32 32 $I 0 29503 $T NCCL_COLLNET_ENABLE=1 SHARP_COLL_ENABLE_SAT=1
echo "IBWARN $(cat /tmp/pair.* /tmp/ring32.* /tmp/sharp32.* 2>/dev/null | grep -c 'Got completion')"
echo ALLPHASES

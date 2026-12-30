I=$JOB_COMPLETION_INDEX
phase(){ # tag nnodes noderank master port env...
 tag=$1 nn=$2 nr=$3 m=$4 port=$5; shift 5
 until getent hosts nccl2-$m.nccl2 >/dev/null; do sleep 1; done
 env TAG=$tag NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,TUNING,COLL NCCL_DEBUG_FILE=/tmp/$tag.%p "$@" timeout -k 10 240 torchrun --nnodes=$nn --nproc_per_node=8 --node_rank=$nr --master_addr=nccl2-$m.nccl2 --master_port=$port /w/bench2.py 2>&1 | grep -vE "OMP_NUM|^\*+$" | tail -40
 echo "PHASE $tag node=$NODE_NAME rc=${PIPESTATUS[0]}"
 if [ $nr = 0 ]; then echo "ALGOS $tag:"; cat /tmp/$tag.* | grep -oE "Algo [A-Za-z_0-9]+ proto [A-Za-z]+" | sort | uniq -c | sort -rn | head -4; echo "SHARPLOG $tag conns=$(cat /tmp/$tag.* | grep -ciE 'via COLLNET')"; cat /tmp/$tag.* | grep -iE "sharp|collnet" | grep -viE "via COLLNET" | sed -E 's/^.*NCCL (INFO|WARN) //; s/[0-9]+/N/g' | sort | uniq -c | sort -rn | head -6; fi
}
phase pair 2 $((I%2)) $((I/2*2)) 29501 NCCL_ALGO=Ring NCCL_COLLNET_ENABLE=0
phase ring8 8 $I 0 29502 NCCL_ALGO=Ring NCCL_COLLNET_ENABLE=0
phase nvls8 8 $I 0 29503 NCCL_ALGO=NVLSTree NCCL_NVLS_ENABLE=1 NCCL_COLLNET_ENABLE=0
phase sharp8 8 $I 0 29504 NCCL_COLLNET_ENABLE=1 SHARP_COLL_ENABLE_SAT=1
echo ALLPHASES

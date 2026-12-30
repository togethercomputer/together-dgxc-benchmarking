source /opt/hpcx/hpcx-init.sh && hpcx_load
mapfile -t H < <(awk 'NF{print $1}' /etc/mpi/hostfile); echo "hosts ${#H[@]}"
run(){ tag=$1 hosts=$2 np=$3; shift 3; E=(); for e in "$@"; do E+=(-x "$e"); done
 timeout -k 10 150 mpirun --allow-run-as-root --prefix $HPCX_MPI_DIR -H $hosts -np $np --map-by ppr:8:node --bind-to none -mca pml ob1 -mca btl self,tcp -mca btl_tcp_if_include eth0 -mca oob_tcp_if_include eth0 -x PATH -x LD_LIBRARY_PATH -x NCCL_SOCKET_IFNAME=eth0 -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,TUNING "${E[@]}" bash -c 'export LD_LIBRARY_PATH=/nn/nvidia/nccl/lib:$LD_LIBRARY_PATH; echo "NODE $NODE_NAME"; export NCCL_IB_HCA=$(for d in /sys/class/infiniband/*; do [ "$(cat $d/ports/1/link_layer)" = InfiniBand ] && grep -q ^400 $d/ports/1/rate && basename $d; done | sort -V | paste -sd,); exec /nccl-tests/build/all_reduce_perf -b 8G -e 8G -g 1 -w 2 -n 10' > /tmp/$tag.log 2>&1; rc=$?
 g=/tmp/$tag.log; echo "RESULT $tag rc=$rc busbw=$(grep -oP 'Avg bus bandwidth\s*:\s*\K[\d.]+' $g) row=[$(grep -E '^ +8589934592' $g | tr -s ' ' | cut -c1-140)] $(grep -m1 'Out of bounds' $g) nodes=$(grep -oE '^NODE .*' $g | sort -u | sed 's/.*-//' | paste -sd+) nccl=$(grep -oE -m1 'NCCL version [0-9.]+' $g) algo=$(grep -oE 'Algo [A-Za-z_0-9]+ proto [A-Za-z]+' $g | sort | uniq -c | sort -rn | head -2 | tr -s ' \n' ' ')"
 [ $rc = 0 ] || { echo "FAILLOG $tag"; grep -E 'WARN|rror|ORTE|abort' $g | cut -c1-200 | sort | uniq -c | sort -rn | head -8; tail -5 $g | cut -c1-200; }; }
T="NCCL_IB_QPS_PER_CONNECTION=2 NCCL_IB_AR_THRESHOLD=0"
for i in 0 2 4 6; do run pair$i ${H[$i]}:8,${H[$((i+1))]}:8 16 $T NCCL_ALGO=Ring NCCL_COLLNET_ENABLE=0 & done; wait
A=$(printf '%s:8,' "${H[@]}"); A=${A%,}
run ring8 $A 64 $T NCCL_ALGO=Ring NCCL_COLLNET_ENABLE=0
run ring8_untuned $A 64 NCCL_ALGO=Ring NCCL_COLLNET_ENABLE=0
run nvls8 $A 64 $T NCCL_ALGO=NVLSTree NCCL_NVLS_ENABLE=1 NCCL_COLLNET_ENABLE=0
run sharp8 $A 64 $T NCCL_COLLNET_ENABLE=1 SHARP_COLL_ENABLE_SAT=1
echo ALLRUNS

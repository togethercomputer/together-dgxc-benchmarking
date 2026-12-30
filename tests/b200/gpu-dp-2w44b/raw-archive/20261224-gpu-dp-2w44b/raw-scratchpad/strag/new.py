import sys,json,urllib.request; from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent)); import find_stragglers_k8s as f
f.KUBECONFIG=str(Path.home()/".kube/config"); f.NAMESPACE="nccl-test"
V="2.32.6"; w=[x for x in json.load(urllib.request.urlopen("https://pypi.org/pypi/nvidia-nccl-cu12/json",timeout=20))["releases"][V] if "x86_64" in x["filename"]][0]
nodes=f.discover_idle(set()); assert len(nodes)==8,nodes
j=f.mpijob("ncclnew",nodes,"ncclnew"); s=j["spec"]["mpiReplicaSpecs"]
fetch=f"""set -e; cd /nn; for i in 1 2 3; do wget -q -T 60 -O w.whl '{w['url']}' && break; sleep 3; done
echo '{w['digests']['sha256']}  w.whl' | sha256sum -c -; python3 -m zipfile -e w.whl . ; rm w.whl; ls -l nvidia/nccl/lib"""
ws=s["Worker"]["template"]["spec"]; m={"name":"nn","mountPath":"/nn"}
ws["initContainers"]=[{"name":"nccl","image":f.IMAGE,"command":["bash","-c",fetch],"volumeMounts":[m]}]
ws["volumes"].append({"name":"nn","emptyDir":{}}); ws["containers"][0]["volumeMounts"].append(m)
L=r'''source /opt/hpcx/hpcx-init.sh && hpcx_load
mapfile -t H < <(awk 'NF{print $1}' /etc/mpi/hostfile); echo "hosts ${#H[@]}"
run(){ tag=$1 hosts=$2 np=$3; shift 3; E=(); for e in "$@"; do E+=(-x "$e"); done
 timeout -k 10 150 mpirun --allow-run-as-root --prefix $HPCX_MPI_DIR -H $hosts -np $np --map-by ppr:8:node --bind-to none -mca pml ob1 -mca btl self,tcp -mca btl_tcp_if_include eth0 -mca oob_tcp_if_include eth0 -x PATH -x LD_LIBRARY_PATH -x NCCL_SOCKET_IFNAME=eth0 -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,TUNING "${E[@]}" bash -c 'export LD_LIBRARY_PATH=/nn/nvidia/nccl/lib:$LD_LIBRARY_PATH; echo "NODE $NODE_NAME"; @@HCA@@; exec /nccl-tests/build/@@TEST@@' > /tmp/$tag.log 2>&1; rc=$?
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
'''.replace("@@HCA@@",f.HCA_PICK).replace("@@TEST@@",f.NCCL_TEST)
s["Launcher"]["template"]["spec"]["containers"][0]["args"]=[L]
ws["containers"][0]["command"]=["bash","-c","echo NODE_NAME=$NODE_NAME >> /etc/environment; echo \"SetEnv NODE_NAME=$NODE_NAME\" >> /etc/ssh/sshd_config; exec /usr/sbin/sshd -De"]
ws["containers"][0]["env"]=[{"name":"NODE_NAME","valueFrom":{"fieldRef":{"fieldPath":"spec.nodeName"}}}]
j["spec"]["runPolicy"]["activeDeadlineSeconds"]=1500; j["spec"]["runPolicy"]["cleanPodPolicy"]="Running"
Path("launch.sh").write_text(L); f.kubectl("apply","-f","-",input_text=json.dumps(j)); print("submitted",nodes)

import sys,json,time; from pathlib import Path; from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).parent)); import find_stragglers_k8s as f
f.KUBECONFIG=str(Path.home()/".kube/config"); f.NAMESPACE="nccl-test"; f.SCHEDULE_TIMEOUT_S=900
orig=f.mpijob
def nvls(name,nodes,rid,sharp=False):
    j=orig(name,nodes,rid,False); c=j["spec"]["mpiReplicaSpecs"]["Launcher"]["template"]["spec"]["containers"][0]
    assert "NCCL_ALGO=Ring" in c["args"][0]
    c["args"][0]=c["args"][0].replace("NCCL_ALGO=Ring","NCCL_ALGO=NVLSTree -x NCCL_NVLS_ENABLE=1"); return j
def idle8():
    for _ in range(36):
        n=f.discover_idle(set())
        left=f.kubectl("get","pods","-n",f.NAMESPACE,"-l","app=nccl-strag","-o","name").strip()
        if len(n)==8 and not left: return n
        time.sleep(5)
    sys.exit(f"nodes not idle: {n}")
if "--dry-run" in sys.argv:
    print(nvls("x",["a","b"],"r")["spec"]["mpiReplicaSpecs"]["Launcher"]["template"]["spec"]["containers"][0]["args"][0]); sys.exit()
for tag,fn,sharp in (("nvls",nvls,False),("sharp",orig,True)):
    nodes=idle8(); rid=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"); out=f.RESULTS_ROOT/f"{rid}-{tag}"; out.mkdir(parents=True)
    f.mpijob=fn; print(f"=== 8-node {tag}",datetime.now(timezone.utc),flush=True)
    r=f.run_wave({f"{tag}8-{rid[-6:]}":nodes},rid,out,sharp); (out/"results.json").write_text(json.dumps(r,indent=1)); print(json.dumps(r,indent=1))
    for l in out.glob("*.log"): print(l,"\n",l.read_text()[-5000:],flush=True)

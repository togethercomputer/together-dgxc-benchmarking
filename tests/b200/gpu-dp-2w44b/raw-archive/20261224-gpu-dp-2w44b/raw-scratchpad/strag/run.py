import sys,json; from pathlib import Path; from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).parent)); import find_stragglers_k8s as f
f.KUBECONFIG=str(Path.home()/".kube/config"); f.NAMESPACE="nccl-test"
f.SCHEDULE_TIMEOUT_S=1500  # first pull of the image can be slow
if "--full" in sys.argv:
    nodes=f.discover_idle(set()); print("full-cluster Ring:",len(nodes),"nodes",flush=True)
    if len(nodes)!=8: sys.exit(f"expected 8 idle nodes, got {nodes}")
    rid=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"); out=f.RESULTS_ROOT/rid; out.mkdir(parents=True,exist_ok=True)
    r=f.run_wave({f"full8-{rid[-6:]}":nodes},rid,out); (out/"results.json").write_text(json.dumps(r,indent=1)); print(json.dumps(r,indent=1)); print("results:",out)
else: sys.exit(f.main())

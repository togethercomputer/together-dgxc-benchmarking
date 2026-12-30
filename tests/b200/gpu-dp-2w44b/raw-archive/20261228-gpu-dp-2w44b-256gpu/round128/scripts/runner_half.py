import os,json,re,statistics as S,subprocess as sp,sys,time,yaml
from pathlib import Path
D=Path(__file__).parent; LOG=D/"logs"; LOG.mkdir(exist_ok=True); NS="nemotron"
SEQ={"qwen3_235b_a22b":4096,"deepseek_v3":4096,"deepseek_v4_flash":4096,"llama31_405b":8192,"nemotron_3_nano":8192,"qwen3_30b_a3b":4096,"llama3_8b":8192,"llama3_70b":8192,"gpt_oss_120b":4096,"nemotron_3_super":8192,"nemotron_3_5_lightning":8192}
def k(*a,inp=None,check=True):
    r=sp.run(["kubectl",*a],input=inp,capture_output=True,text=True)
    if check and r.returncode: raise RuntimeError(r.stderr)
    return r.stdout
def log(*a): print(time.strftime("%H:%M:%S"),*a,flush=True)
NODES=sorted(k("get","nodes","-l","nvidia.com/gpu.present=true","-o","jsonpath={.items[*].metadata.name}").split())
import os as _o
ALL=list(NODES)
NODES=[n for n in NODES if n not in _o.environ.get("AVOID","").split(",")]
assert len(NODES)>=16,NODES
WF=yaml.safe_load(open(D/os.environ.get("WF_FILE","bench_workflow.yaml")))
def submit(tag,p):
    w=json.loads(json.dumps(WF)); w["metadata"]["generateName"]=f"{tag.replace('_','-')}-"
    w["metadata"]["labels"]={"bench":tag}
    for x in w["spec"]["arguments"]["parameters"]:
        if x["name"] in p: x["value"]=str(p[x["name"]])
    return k("create","-f","-","-o","jsonpath={.metadata.name}",inp=json.dumps(w)).strip()
def wait(names,timeout):
    t0=time.time(); st={}
    while time.time()-t0<timeout:
        st={n:k("get","wf","-n",NS,n,"-o","jsonpath={.status.phase}",check=False) for n in names}
        if all(s in("Succeeded","Failed","Error") for s in st.values()): return st
        for n in names:  # keep a log tail while running: a failed run's Job and pods are deleted by the cleanup step
            for pod in k("get","pods","-n",NS,"-l",f"batch.kubernetes.io/job-name={n}-train","-o","jsonpath={.items[*].metadata.name}",check=False).split():
                tail=k("logs","-n",NS,pod,"--tail=300",check=False)
                if tail: (LOG/f"{pod}.tail.log").write_text(tail)
                if os.environ.get("FULL_LOGS"):  # full log without NCCL INFO noise, kept in case the pod is deleted
                    full=k("logs","-n",NS,pod,"--tail=-1",check=False)
                    if full: (LOG/f"{pod}.full.log").write_text("\n".join(l for l in full.splitlines() if "NCCL INFO" not in l))
        time.sleep(30)
    for n,s in st.items():
        if s not in("Succeeded","Failed","Error"):
            k("patch","wf","-n",NS,n,"--type=merge","-p",'{"spec":{"shutdown":"Stop"}}',check=False); st[n]="TimedOut"
    return st
def lastlog(wf,nodes):
    pod=k("get","pods","-n",NS,"-l",f"batch.kubernetes.io/job-name={wf}-train,batch.kubernetes.io/job-completion-index={nodes-1}","-o","jsonpath={.items[0].metadata.name}",check=False)
    txt=k("logs","-n",NS,pod,"--tail=-1",check=False) if pod else ""
    (LOG/f"{wf}.last.log").write_text(txt)
    node=k("get","pod","-n",NS,pod,"-o","jsonpath={.spec.nodeName}",check=False) if pod else "?"
    return txt,node
def parse(txt,gbs,seq,ngpu,ref,wfname=''):
    t={int(m[1]):float(m[2])/1000 for m in re.finditer(r"iteration +(\d+)/ *\d+ .*?elapsed time per iteration \(ms\): ([\d.]+)",txt)}
    s=[t[i] for i in sorted(t) if i>=5]
    if not s:
        txt=txt or "\n".join(f.read_text() for f in sorted(LOG.glob(f"{wfname}-train-*.tail.log")))
        err=[l for l in txt.splitlines() if re.search(r"Error|Traceback|OutOfMemory|CUDA error",l) and "triton" not in l.lower()][-3:]
        return {"steps":0,"error":" / ".join(x[-150:] for x in err)}
    m=re.search(r"seq_length\W{0,4}(\d{3,6})",txt); seq=int(m[1]) if m else seq
    mean=S.mean(s); med=S.median(s); tok=gbs*seq/mean/ngpu
    tf=[float(x) for x in re.findall(r"throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)",txt)[4:]]
    return {"steps":len(s),"last_step":max(t),"seq":seq,"mean_s":round(mean,3),"median_s":round(med,3),"min_s":round(min(s),2),"max_s":round(max(s),2),
            "slow":sum(x>med*1.05 for x in s),"tok_s_gpu":round(tok),"vs_nvidia_pct":round(tok/ref*100,1),"tflops":round(S.mean(tf)) if tf else None,"step_times":[round(x,2) for x in s]}
def xid():
    out={}
    for line in k("get","pods","-n","gpu-operator","-o","custom-columns=P:.metadata.name,N:.spec.nodeName","--no-headers").splitlines():
        p,n=line.split()
        if "nvidia-gpu-driver" in p: out[n[-5:]]=k("exec","-n","gpu-operator",p,"-c","nvidia-driver-ctr","--","sh","-c","dmesg | grep -c 'NVRM: Xid'",check=False).strip()
    return out
res=D/(sys.argv[1] if len(sys.argv)>1 else "results.jsonl"); base=xid(); log("Xid baseline",base)
only=set(sys.argv[2:])
import os
for line in open(D/os.environ.get("PLAN","plan.tsv")):
    if line.startswith("#") or not line.strip(): continue
    cols=line.rstrip('\n').split("\t")+["","","","",""]
    bid,mode,fam,rec,dt,gpn,steps,ref,refc,sharp,offline=cols[:11]; ref=int(ref); gpn=int(gpn)
    image,extra,tmo,only_nodes,xenv=cols[11:16]; tmo=int(tmo or 3000)
    if only and bid not in only: continue
    common=dict(model_family=fam,model_recipe=rec,compute_dtype=dt,global_batch_per_node=gpn,max_steps=steps,sharp=sharp,transformers_offline=offline)
    if image: common['image']=image
    if extra: common['extra_args']=extra
    if xenv: common['extra_env']=xenv
    if mode=="single":
        names={submit(bid,dict(common,nodes=1,exclude_nodes=json.dumps([x for x in NODES if x!=n]))):n for n in (only_nodes.split(',') if only_nodes else NODES)}; nodes=1
    else:  # multi:N  or  multi:NxK (K concurrent copies on disjoint node groups)
        spec=mode.split(":")[1] if ":" in mode else "32"; nodes,copies=(map(int,spec.split("x")) if "x" in spec else (int(spec),1))
        if copies==1 and nodes==len(NODES) and not os.environ.get("AVOID"): names={submit(bid,dict(common,nodes=nodes)):"all"}
        else:
            names={}
            for c in range(copies):
                grp=NODES[c*nodes:(c+1)*nodes]
                names[submit(bid,dict(common,nodes=nodes,exclude_nodes=json.dumps([x for x in ALL if x not in grp])))]=f"group{c}"
    log("START",bid,list(names))
    st=wait(list(names),timeout=tmo)
    for wf,pin in names.items():
        txt,node=lastlog(wf,nodes); r=parse(txt,gpn*nodes,SEQ[rec],8*nodes,ref,wf)
        r.update(id=bid,wf=wf,status=st[wf],node=node[-5:] if nodes==1 else f"{nodes} nodes {pin}",dtype=dt,recipe=rec,ref=ref,ref_container=refc)
        open(res,"a").write(json.dumps(r)+"\n")
        log("RESULT",bid,r["node"],r["status"],{x:r.get(x) for x in("steps","mean_s","median_s","slow","tok_s_gpu","vs_nvidia_pct","tflops","error")})
    now=xid(); new={n:int(now[n])-int(base.get(n,0)) for n in now if now[n].isdigit() and int(now[n])!=int(base.get(n,0))}
    log("XID new since last check:",new or "none"); base=now
log("ALL BENCHMARKS DONE")

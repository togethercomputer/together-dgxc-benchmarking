import json,sys,os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"runner.py")).read()
exec(src.split("res=D/")[0])
I="nvcr.io/nvidia/nemo:26.04.01"
V=[("base","gpu-dp-2w44b-6k8xp",":"),
   ("nocudnnln","gpu-dp-2w44b-8hppn","export NVTE_NORM_FWD_USE_CUDNN=0 NVTE_NORM_BWD_USE_CUDNN=0"),
   ("noexpseg","gpu-dp-2w44b-9s8ts","export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False NCCL_GRAPH_REGISTER=1"),
   ("nvenv","gpu-dp-2w44b-bdvgv","export NVTE_NORM_FWD_USE_CUDNN=0 NVTE_NORM_BWD_USE_CUDNN=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False NCCL_GRAPH_REGISTER=1")]
res=D/sys.argv[1]
names={}
for tag,node,env in V:
    p=dict(model_family="qwen",model_recipe="qwen3_30b_a3b",compute_dtype="fp8_mx",global_batch_per_node=512,max_steps=40,sharp=0,transformers_offline=0,image=I,extra_env=env,nodes=1,exclude_nodes=json.dumps([x for x in NODES if x!=node]))
    names[submit("ab_"+tag,p)]=tag
log("START A/B",names)
st=wait(list(names),timeout=2100)
for wf,tag in names.items():
    txt,node=lastlog(wf,1); r=parse(txt,512,4096,8,27136,wf); r.update(id="ab_"+tag,wf=wf,status=st[wf],node=node[-5:])
    open(res,"a").write(json.dumps(r)+"\n")
    log("RESULT",tag,r["node"],r["status"],{x:r.get(x) for x in("steps","mean_s","median_s","slow","tok_s_gpu","vs_nvidia_pct","error")})
log("AB DONE")

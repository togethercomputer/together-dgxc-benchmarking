import os,time,torch,torch.distributed as dist
from datetime import timedelta
tag=os.environ["TAG"]; lr=int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr)
dist.init_process_group("nccl",timeout=timedelta(seconds=150)); r=dist.get_rank(); n=dist.get_world_size()
h=[None]*n; dist.all_gather_object(h,os.environ["NODE_NAME"][-5:]); nodes="+".join(sorted(set(h)))
def p(*a):
    if r==0: print("RESULT",tag,nodes if n==16 else f"{n//8}nodes",*a,flush=True)
for size in ([1<<33] if n==16 else [1<<30,1<<33]):
    t=torch.full((size//4,),float(r+1),device="cuda"); dist.all_reduce(t)
    ok=torch.tensor([int(bool((t==n*(n+1)/2).all()))],device="cuda"); dist.all_reduce(ok,op=dist.ReduceOp.MIN)
    t.zero_(); it=20
    for _ in range(5): dist.all_reduce(t)
    bw=[]
    for _ in range(5):
        torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize(); s=time.perf_counter()
        for _ in range(it): dist.all_reduce(t)
        torch.cuda.synchronize(); e=torch.tensor([time.perf_counter()-s],device="cuda",dtype=torch.float64); dist.all_reduce(e,op=dist.ReduceOp.MAX)
        bw.append(size/(e.item()/it)*2*(n-1)/n/1e9)
    p(f"{size>>20}MiB","correct" if ok.item() else "WRONG",f"busbw_avg={sum(bw)/len(bw):.1f}","runs="+",".join(f"{b:.1f}" for b in bw)); del t
dist.destroy_process_group()

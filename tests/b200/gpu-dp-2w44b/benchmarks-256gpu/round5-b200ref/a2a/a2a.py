import os,time,torch,torch.distributed as dist
from datetime import timedelta
tag=os.environ["TAG"]; lr=int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr)
dist.init_process_group("nccl",timeout=timedelta(seconds=200)); r=dist.get_rank(); n=dist.get_world_size()
node=os.environ["NODE_NAME"][-5:]
def p(*a):
    if r==0: print("RESULT",tag,f"{n//8}nodes",node if n==8 else "",*a,flush=True)
# per-rank buffer sizes: total bytes each rank sends (split evenly over all n ranks)
for size in [1<<24, 1<<27, 1<<30]:
    numel=size//2
    x=torch.arange(numel,device="cuda",dtype=torch.bfloat16)*0+r; y=torch.empty_like(x)
    dist.all_to_all_single(y,x)                      # correctness: chunk j must come from rank j
    ch=numel//n; exp=torch.arange(n,device="cuda").repeat_interleave(ch).to(torch.bfloat16)
    ok=torch.tensor([int(bool((y[:ch*n]==exp).all()))],device="cuda"); dist.all_reduce(ok,op=dist.ReduceOp.MIN)
    for _ in range(5): dist.all_to_all_single(y,x)
    it=20 if size<(1<<30) else 10; bw=[]; lat=[]
    for _ in range(5):
        torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize(); s=time.perf_counter()
        for _ in range(it): dist.all_to_all_single(y,x)
        torch.cuda.synchronize(); e=torch.tensor([time.perf_counter()-s],device="cuda",dtype=torch.float64); dist.all_reduce(e,op=dist.ReduceOp.MAX)
        t=e.item()/it; lat.append(t*1e3); bw.append(size/t*(n-1)/n/1e9)
    p(f"{size>>20}MiB","correct" if ok.item() else "WRONG",f"busbw_avg={sum(bw)/len(bw):.1f}GB/s",f"min={min(bw):.1f}",f"ms_avg={sum(lat)/len(lat):.2f}","runs="+",".join(f"{b:.1f}" for b in bw))
    del x,y
dist.destroy_process_group()

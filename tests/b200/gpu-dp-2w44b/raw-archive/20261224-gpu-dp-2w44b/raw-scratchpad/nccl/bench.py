import os,time,torch,torch.distributed as dist
from datetime import timedelta
lr=int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr)
dist.init_process_group("nccl",timeout=timedelta(seconds=300)); r=dist.get_rank(); n=dist.get_world_size()
hosts=[None]*n; dist.all_gather_object(hosts,os.environ.get("NODE_NAME"))
if r==0: print("world",n,"nodes",sorted(set(hosts)),"torch",torch.__version__,"nccl",torch.cuda.nccl.version(),flush=True)
x=torch.full((1<<20,),float(r+1),device="cuda"); dist.all_reduce(x)
ok=torch.tensor([int(bool((x==n*(n+1)/2).all()))],device="cuda"); dist.all_reduce(ok,op=dist.ReduceOp.MIN)
if r==0: print("correctness","PASS" if ok.item() else "FAIL",flush=True)
del x
for size in [1<<20,1<<24,1<<27,1<<30,1<<32,1<<33]:
    t=torch.zeros(size//4,device="cuda"); it=200 if size<=1<<24 else 50 if size<=1<<30 else 30
    for _ in range(10): dist.all_reduce(t)
    res=[]
    for _ in range(3):
        torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize(); s=time.perf_counter()
        for _ in range(it): dist.all_reduce(t)
        torch.cuda.synchronize(); e=torch.tensor([time.perf_counter()-s],device="cuda",dtype=torch.float64); dist.all_reduce(e,op=dist.ReduceOp.MAX); res.append(e.item()/it)
    if r==0: print(f"size {size/2**20:7.0f} MiB  avg {sum(res)/3*1e3:9.3f} ms  busbw GB/s runs: "+" ".join(f"{size/x*2*(n-1)/n/1e9:.1f}" for x in res),flush=True)
    del t
if r==0: print("DONE",flush=True)
dist.destroy_process_group()

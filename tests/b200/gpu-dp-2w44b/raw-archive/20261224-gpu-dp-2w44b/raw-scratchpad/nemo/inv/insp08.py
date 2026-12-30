import subprocess,re,glob,os,sys
MB="/opt/Megatron-Bridge"
print("commit:",subprocess.run(["git","-C",MB,"rev-parse","HEAD"],capture_output=True,text=True).stdout.strip())
pp=glob.glob(MB+"/scripts/performance/**/perf_plugins.py",recursive=True); print("perf_plugins:",pp)
src=open(pp[0]).read() if pp else ""
for kw in ["del_cudnn_ln","expandable_segments","NCCL_GRAPH_REGISTER","CUDA_DEVICE_MAX_CONNECTIONS","NVLINK_DOMAIN_SIZE"]:
    for m in re.finditer(r".*"+kw+r".*",src): print("PP|",m.group(0).strip()[:200])
n=src.find("del_cudnn_ln"); print("----cudnn rule ctx----"); 
for m in re.finditer(r"del_cudnn_ln",src): print(src[max(0,m.start()-900):m.start()+300]); break
sys.path.insert(0,MB+"/scripts/performance"); sys.path.insert(0,MB+"/src")
import importlib
for mod,names in [("configs.qwen.qwen3_workload_base_configs",["QWEN3_30B_A3B_PRETRAIN_CONFIG_B200_BF16_V1","QWEN3_30B_A3B_PRETRAIN_CONFIG_B200_FP8_MX_V1"]),
                  ("configs.gpt_oss.gpt_oss_workload_base_configs",["GPT_OSS_120B_PRETRAIN_CONFIG_B200_BF16_V1"]),
                  ("configs.nemotronh.nemotron_3_super_workload_base_configs",["NEMOTRON_3_SUPER_PRETRAIN_CONFIG_B200_BF16_V1"]),
                  ("configs.nemotronh.nemotron_3_5_lightning_workload_base_configs",["NEMOTRON_3_5_LIGHTNING_PRETRAIN_CONFIG_B200_BF16_V1","NEMOTRON_3_5_LIGHTNING_PRETRAIN_CONFIG_B200_FP8_MX_V1"])]:
    try: m=importlib.import_module(mod)
    except Exception as e: print("IMPORTERR",mod,e); 
    else:
        allb=[x for x in dir(m) if "B200" in x and "PRETRAIN" in x]; print("##",mod,allb)
        for nme in allb:
            c=getattr(m,nme); d={k:getattr(c,k) for k in dir(c) if not k.startswith("_") and not callable(getattr(c,k))}
            print(nme,{k:v for k,v in d.items() if k in("num_gpus","global_batch_size","micro_batch_size","tensor_model_parallel_size","pipeline_model_parallel_size","expert_model_parallel_size","moe_flex_dispatcher_backend","cuda_graph_impl","cuda_graph_scope","moe_a2a_overlap","recompute_modules")})

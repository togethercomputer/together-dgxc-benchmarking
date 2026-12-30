import sys, importlib, pkgutil, dataclasses
sys.path.insert(0, "/opt/Megatron-Bridge/scripts/performance")
import configs
rows = []
for m in pkgutil.walk_packages(configs.__path__, "configs."):
    if not m.name.endswith("workload_base_configs"): continue
    try: mod = importlib.import_module(m.name)
    except Exception as e: print("ERR", m.name, e); continue
    for k, v in vars(mod).items():
        if "B200" in k and "GB200" not in k and dataclasses.is_dataclass(v):
            ep = getattr(v, "expert_model_parallel_size", None) or 1
            rows.append((k, getattr(v, "num_gpus", None), ep, getattr(v, "moe_flex_dispatcher_backend", None)))
for r in sorted(rows): print("\t".join(map(str, r)))

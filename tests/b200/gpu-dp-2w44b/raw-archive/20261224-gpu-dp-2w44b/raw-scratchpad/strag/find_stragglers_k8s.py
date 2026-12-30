#!/usr/bin/env python3
"""find_stragglers_k8s.py: find bad GPU nodes on a Kubernetes cluster with NCCL all_reduce.

Same method as find_stragglers.py (Slurm), run as Kubeflow MPIJobs instead of sbatch:

  Round 1  Split the idle GPU nodes into disjoint 2-node groups and run one 2-node
           all_reduce_perf MPIJob per group, all at once. A group that hangs, fails, or
           is far below the in-run median is bad.
  Round 2  Pair each node of a bad group with its own healthy node (from a healthy
           group) and rerun. The node whose pair is bad again is the culprit.

Usage:
  find_stragglers_k8s.py                       # both rounds, all idle GPU nodes
  find_stragglers_k8s.py --dry-run             # print the plan and one MPIJob
  find_stragglers_k8s.py --max-nodes 4         # smoke test
  find_stragglers_k8s.py --exclude gpu-a,gpu-b
"""

import argparse
import json
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

KUBECONFIG = str(Path.home() / ".kube" / "s1-tenant.yaml")
NAMESPACE = "nemotron"
IMAGE = "docker.io/togethercomputer/gerber:latest"
GPUS_PER_NODE = 8
RESULTS_ROOT = Path.home() / "nccl-stragglers"

Z_SUSPECT, Z_SEVERE = 2.0, 5.0
STDDEV_FLOOR_FRAC = 0.005
POLL_S = 15
SCHEDULE_TIMEOUT_S = 600  # workers not all Running by then -> schedule_fail
JOB_TIMEOUT_S = 240  # launcher Running this long with no result -> timed_out

AVG_BUSBW_RE = re.compile(r"Avg bus bandwidth\s*:\s*([\d.]+)")
NCCL_TEST = "all_reduce_perf -b 8G -e 8G -g 1 -w 2 -n 10"

# Pick the 400G InfiniBand HCAs in the pod, as the cluster's own NCCL MPIJobs do.
HCA_PICK = (
    "export NCCL_IB_HCA=$(for d in /sys/class/infiniband/*; do "
    '[ "$(cat $d/ports/1/link_layer)" = InfiniBand ] && grep -q ^400 $d/ports/1/rate && basename $d; '
    "done | sort -V | paste -sd,)"
)


def kubectl(*args: str, input_text: str | None = None, check: bool = True) -> str:
    r = subprocess.run(
        ["kubectl", "--kubeconfig", KUBECONFIG, *args], input=input_text, capture_output=True, text=True
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def discover_idle(exclude: set[str]) -> list[str]:
    nodes = json.loads(kubectl("get", "nodes", "-l", "nvidia.com/gpu.present=true", "-o", "json"))["items"]
    pods = json.loads(kubectl("get", "pods", "-A", "-o", "json", "--field-selector=status.phase=Running"))["items"]
    busy = set()
    for p in pods:
        for c in p["spec"]["containers"]:
            if int(c.get("resources", {}).get("requests", {}).get("nvidia.com/gpu", 0)):
                busy.add(p["spec"].get("nodeName"))
    idle = []
    for n in nodes:
        name = n["metadata"]["name"]
        ready = any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"]["conditions"])
        if ready and not n["spec"].get("unschedulable") and name not in busy and name not in exclude:
            idle.append(name)
    return sorted(idle)


def mpijob(name: str, nodes: list[str], run_id: str, sharp: bool = False) -> dict:
    np_ = len(nodes) * GPUS_PER_NODE
    if sharp:
        # SHARP via CollNet; INFO/INIT,NET logs show how many connections went "via COLLNET/SHARP".
        nccl_env = "-x NCCL_COLLNET_ENABLE=1 -x SHARP_COLL_ENABLE_SAT=1 -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,NET "
    else:
        nccl_env = "-x NCCL_DEBUG=WARN -x NCCL_COLLNET_ENABLE=0 -x NCCL_ALGO=Ring "
    launch = (
        "source /opt/hpcx/hpcx-init.sh && hpcx_load\n"
        f"mpirun --allow-run-as-root --prefix $HPCX_MPI_DIR -np {np_} --map-by ppr:{GPUS_PER_NODE}:node --bind-to none "
        "-mca pml ob1 -mca btl self,tcp -mca btl_tcp_if_include eth0 -mca oob_tcp_if_include eth0 "
        "-x PATH -x LD_LIBRARY_PATH -x NCCL_SOCKET_IFNAME=eth0 "
        + nccl_env
        + "-x NCCL_IB_QPS_PER_CONNECTION=2 -x NCCL_IB_AR_THRESHOLD=0 "
        f"bash -c 'echo \"host=$(hostname) rank=$OMPI_COMM_WORLD_RANK\" >&2; {HCA_PICK}; exec /nccl-tests/build/{NCCL_TEST}'"
    )
    if sharp:
        # 880 ranks at INFO overflow the container log, so keep the full log in the pod and print a summary.
        launch += (
            " > /tmp/nccl.log 2>&1; rc=$?\n"
            "grep -v 'NCCL INFO' /tmp/nccl.log | grep -v '^host='\n"
            "echo \"COLLNET_SHARP_CONNS $(grep -c 'via COLLNET/SHARP' /tmp/nccl.log)\"\n"
            "grep 'NCCL INFO' /tmp/nccl.log | grep -iE 'sharp|collnet' | grep -v 'via COLLNET/SHARP' "
            "| sed -E 's/^[^ ]+ +//; s/[0-9]+/N/g' | sort | uniq -c | sort -rn | head -30\n"
            "exit $rc\n"
        )
    else:
        launch += "\n"
    labels = {"app": "nccl-strag", "strag-run": run_id}
    return {
        "apiVersion": "kubeflow.org/v2beta1",
        "kind": "MPIJob",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": labels},
        "spec": {
            "slotsPerWorker": GPUS_PER_NODE,
            "launcherCreationPolicy": "WaitForWorkersReady",
            "mpiImplementation": "OpenMPI",
            "sshAuthMountPath": "/root/.ssh",
            "runPolicy": {"backoffLimit": 0, "cleanPodPolicy": "All"},
            "mpiReplicaSpecs": {
                "Launcher": {
                    "replicas": 1,
                    "template": {
                        "metadata": {"labels": labels},
                        "spec": {
                            "tolerations": [{"operator": "Exists"}],
                            "containers": [
                                {"name": "launcher", "image": IMAGE, "command": ["bash", "-c"], "args": [launch]}
                            ],
                        },
                    },
                },
                "Worker": {
                    "replicas": len(nodes),
                    "template": {
                        "metadata": {"labels": labels},
                        "spec": {
                            "nodeSelector": {"nvidia.com/gpu.present": "true"},
                            "tolerations": [{"operator": "Exists"}],
                            "affinity": {
                                "nodeAffinity": {
                                    "requiredDuringSchedulingIgnoredDuringExecution": {
                                        "nodeSelectorTerms": [
                                            {
                                                "matchExpressions": [
                                                    {"key": "kubernetes.io/hostname", "operator": "In", "values": nodes}
                                                ]
                                            }
                                        ]
                                    }
                                },
                                "podAntiAffinity": {
                                    "requiredDuringSchedulingIgnoredDuringExecution": [
                                        {
                                            "labelSelector": {
                                                "matchLabels": {
                                                    "training.kubeflow.org/job-name": name,
                                                    "training.kubeflow.org/job-role": "worker",
                                                }
                                            },
                                            "topologyKey": "kubernetes.io/hostname",
                                        }
                                    ]
                                },
                            },
                            "containers": [
                                {
                                    "name": "worker",
                                    "image": IMAGE,
                                    "command": ["/usr/sbin/sshd", "-De"],
                                    "resources": {
                                        "limits": {"nvidia.com/gpu": GPUS_PER_NODE, "rdma/infiniband": 1}
                                    },
                                    "securityContext": {"capabilities": {"add": ["IPC_LOCK", "SYS_RESOURCE"]}},
                                    "volumeMounts": [{"mountPath": "/dev/shm", "name": "shm"}],
                                }
                            ],
                            "volumes": [{"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}}],
                        },
                    },
                },
            },
        },
    }


def run_wave(jobs: dict[str, list[str]], run_id: str, outdir: Path, sharp: bool = False) -> dict[str, dict]:
    """Submit one MPIJob per entry, watch them all, return {name: result}."""
    for name, nodes in jobs.items():
        kubectl("apply", "-f", "-", input_text=json.dumps(mpijob(name, nodes, run_id, sharp)))
    t0 = time.time()
    res = {n: {"nodes": nodes, "status": "pending", "busbw": None, "launcher_start": None} for n, nodes in jobs.items()}
    while any(r["status"] == "pending" for r in res.values()):
        time.sleep(POLL_S)
        pods = json.loads(kubectl("get", "pods", "-n", NAMESPACE, "-l", f"strag-run={run_id}", "-o", "json"))["items"]
        by_job: dict[str, list[dict]] = {}
        for p in pods:
            by_job.setdefault(p["metadata"]["labels"].get("training.kubeflow.org/job-name", ""), []).append(p)
        for name, r in res.items():
            if r["status"] != "pending":
                continue
            ps = by_job.get(name, [])
            workers = [p for p in ps if p["metadata"]["labels"].get("training.kubeflow.org/job-role") == "worker"]
            launcher = [p for p in ps if p["metadata"]["labels"].get("training.kubeflow.org/job-role") == "launcher"]
            r["worker_nodes"] = sorted(p["spec"].get("nodeName") or "?" for p in workers)
            log = ""
            if launcher:
                lp = launcher[0]
                phase = lp["status"].get("phase")
                if phase in ("Running", "Succeeded", "Failed"):
                    r["launcher_start"] = r["launcher_start"] or time.time()
                    log = kubectl("logs", "-n", NAMESPACE, lp["metadata"]["name"], check=False)
                m = AVG_BUSBW_RE.search(log)
                if m:
                    r.update(status="completed", busbw=float(m.group(1)))
                elif phase == "Failed" or (phase == "Succeeded" and not m):
                    r["status"] = "failed"
                elif r["launcher_start"] and time.time() - r["launcher_start"] > JOB_TIMEOUT_S:
                    r["status"] = "timed_out"
            elif time.time() - t0 > SCHEDULE_TIMEOUT_S:
                r["status"] = "schedule_fail"
                r["worker_phases"] = {p["spec"].get("nodeName") or p["metadata"]["name"]: p["status"].get("phase") for p in workers}
            if r["status"] != "pending":
                (outdir / f"{name}.log").write_text(log)
                r["errors"] = [ln for ln in log.splitlines() if re.search(r"WARN|error|Error|failed|ORTE|abort", ln)][:20]
                r["elapsed_s"] = round(time.time() - t0)
                kubectl("delete", "mpijob", "-n", NAMESPACE, name, "--wait=false", check=False)
                print(f"  {name:22s} {r['status']:13s} busbw={r['busbw']}  {' '.join(r['nodes'])}", flush=True)
    return res


def baseline(vals: list[float]) -> dict | None:
    if len(vals) < 4:
        return None
    s = sorted(vals)
    q = s[len(s) // 4 : len(s) - len(s) // 4]  # middle half
    med = statistics.median(q)
    sd = max(statistics.pstdev(q), med * STDDEV_FLOOR_FRAC)
    return {"median": med, "stddev": sd, "n": len(vals)}


def classify(r: dict, base: dict | None) -> str:
    if r["status"] != "completed":
        return r["status"]
    if not base:
        return "healthy"
    z = (r["busbw"] - base["median"]) / base["stddev"]
    r["z"] = round(z, 1)
    return "severe" if z < -Z_SEVERE else "suspect" if z < -Z_SUSPECT else "healthy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude", default="", help="comma-separated node names to leave out")
    ap.add_argument("--max-nodes", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-localize", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="shuffle nodes before pairing (0 = sorted order)")
    ap.add_argument("--sharp", action="store_true", help="run with SHARP (CollNet) instead of plain Ring")
    a = ap.parse_args()

    nodes = discover_idle({x for x in a.exclude.split(",") if x})
    if a.seed:
        random.Random(a.seed).shuffle(nodes)
    if a.max_nodes:
        nodes = nodes[: a.max_nodes]
    if len(nodes) % 2:
        print(f"odd node count, leaving out {nodes[-1]} in round 1")
        nodes = nodes[:-1]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    groups = {f"strag-{run_id[-6:]}-g{i:03d}": nodes[2 * i : 2 * i + 2] for i in range(len(nodes) // 2)}
    print(f"run {run_id}: {len(nodes)} idle GPU nodes -> {len(groups)} 2-node groups, test: {NCCL_TEST}")
    if a.dry_run:
        for g, ns in groups.items():
            print(f"  {g}: {' '.join(ns)}")
        print(json.dumps(mpijob(next(iter(groups)), next(iter(groups.values())), run_id), indent=1))
        return
    outdir = RESULTS_ROOT / run_id
    outdir.mkdir(parents=True, exist_ok=True)

    print("\n== Round 1: 2-node sweep")
    r1 = run_wave(groups, run_id, outdir, a.sharp)
    base = baseline([r["busbw"] for r in r1.values() if r["busbw"] is not None])
    for r in r1.values():
        r["verdict"] = classify(r, base)
    bad = {g: r for g, r in r1.items() if r["verdict"] != "healthy"}
    print(f"\nbaseline busbw: {base}")
    print(f"bad groups: {len(bad)} / {len(r1)}")
    for g, r in sorted(r1.items(), key=lambda kv: kv[1]["busbw"] or -1):
        if r["verdict"] != "healthy":
            print(f"  {g}: {r['verdict']:13s} busbw={r['busbw']} z={r.get('z')}  {' '.join(r['nodes'])}")

    r2: dict[str, dict] = {}
    if bad and not a.skip_localize:
        healthy_pool = [n for r in r1.values() if r["verdict"] == "healthy" for n in r["nodes"]]
        random.Random(1).shuffle(healthy_pool)
        cands = [n for r in bad.values() for n in r["nodes"]]
        if len(cands) > len(healthy_pool):
            print(f"too many candidates ({len(cands)}) for the healthy pool ({len(healthy_pool)}), localizing the first {len(healthy_pool)}")
            cands = cands[: len(healthy_pool)]
        print(f"\n== Round 2: localize {len(cands)} candidate nodes, each with its own healthy partner")
        jobs = {f"strag-{run_id[-6:]}-c{i:03d}": [c, healthy_pool[i]] for i, c in enumerate(cands)}
        r2 = run_wave(jobs, run_id, outdir, a.sharp)
        for r in r2.values():
            r["verdict"] = classify(r, base)
            r["candidate"] = r["nodes"][0]

    culprits = sorted(r["candidate"] for r in r2.values() if r["verdict"] != "healthy")
    print("\n== Result")
    for r in sorted(r2.values(), key=lambda r: r["candidate"]):
        print(f"  {r['candidate']:24s} {r['verdict']:13s} busbw={r['busbw']} z={r.get('z')}  (partner {r['nodes'][1]})")
    print(f"bad nodes: {culprits or 'none'}")
    (outdir / "results.json").write_text(
        json.dumps({"run": run_id, "test": NCCL_TEST, "baseline": base, "round1": r1, "round2": r2, "bad_nodes": culprits}, indent=1)
    )
    print(f"results: {outdir}/results.json")


if __name__ == "__main__":
    sys.exit(main())

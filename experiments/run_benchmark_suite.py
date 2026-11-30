import subprocess
import time
import json
import csv
import os
import statistics
from datetime import datetime
import collections
import numpy as np
import pandas as pd

# --- Benchmark Configuration ---
RUNS_PER_BASELINE = 3
SETTLE_TIME_SECONDS = 60
DEFAULT_TASKS = 150

BASELINES = {
    "Default_Scheduler": ("default-scheduler", None),
    "Single-Agent_PPO": ("agentic-kube-scheduler", "us-central1-docker.pkg.dev/project-4dcd5d3f-58ef-4707-a20/agentic-kube-repo/ppo-extender:v4"),
    "MAPPO_SOTA": ("agentic-kube-scheduler", "us-central1-docker.pkg.dev/project-4dcd5d3f-58ef-4707-a20/agentic-kube-repo/mappo-extender:v3"),
    "NSGA-II_Upper_Bound": ("agentic-kube-scheduler", "us-central1-docker.pkg.dev/project-4dcd5d3f-58ef-4707-a20/agentic-kube-repo/nsga2-extender:v2"),
    "Agentic-Kube_MARL": ("agentic-kube-scheduler", "us-central1-docker.pkg.dev/project-4dcd5d3f-58ef-4707-a20/agentic-kube-repo/extender:v10")
}

SCENARIOS = ["Alibaba_Trace", "Diurnal_Microservices", "Flash_Crowd_Bursts"]


class LiveWorkloadInjector:
    """Generates and pipes synthetic Kubernetes manifests to kubectl in real-time."""
    def __init__(self, scheduler_name="agentic-kube-scheduler"):
        self.scheduler_name = scheduler_name
        self.archetypes = [
            {"tier": "frontend", "cpu": "500m", "mem": "512Mi", "priority": 3},
            {"tier": "gateway", "cpu": "1000m", "mem": "1024Mi", "priority": 3},
            {"tier": "worker", "cpu": "2000m", "mem": "4096Mi", "priority": 2},
            {"tier": "redis", "cpu": "250m", "mem": "2048Mi", "priority": 1},
            {"tier": "analytics", "cpu": "4000m", "mem": "8192Mi", "priority": 1}
        ]

    def build_pod_manifest(self, pod_name, service_id, cpu_req, mem_req, priority):
        sched_field = "" if self.scheduler_name == "default-scheduler" else f"schedulerName: {self.scheduler_name}"
        return f"""
apiVersion: v1
kind: Pod
metadata:
  name: {pod_name}
  namespace: default
  labels:
    benchmark: alibaba-trace-eval
    service_id: {service_id}
spec:
  {sched_field}
  restartPolicy: Never
  containers:
  - name: workload
    image: registry.k8s.io/pause:3.9
    resources:
      requests:
        cpu: "{cpu_req}"
        memory: "{mem_req}"
      limits:
        cpu: "{cpu_req}"
        memory: "{mem_req}"
"""

    def stream_workload(self, scenario, total_tasks=150):
        services = [f"svc-tier-{i}" for i in range(1, 12)]
        
        if scenario == "Diurnal_Microservices":
            rates = [2.0 * (1.0 + 2.5 * np.sin(np.pi * i / total_tasks)**2) for i in range(total_tasks)]
        elif scenario == "Flash_Crowd_Bursts":
            rates = [25.0 if (i % 30) < 6 else 1.5 for i in range(total_tasks)]
        else:
            rates = [4.0] * total_tasks

        print(f"   [+] Streaming {total_tasks} pods under pattern '{scenario}'...")
        manifests = []
        for i in range(total_tasks):
            arch = self.archetypes[i % len(self.archetypes)]
            svc = services[i % len(services)]
            pod_name = f"eval-{scenario.lower()[:4]}-{svc}-{i}"
            manifests.append(self.build_pod_manifest(pod_name, svc, arch["cpu"], arch["mem"], arch["priority"]))

        batch_manifest = "---\n".join(manifests)
        proc = subprocess.Popen(["kubectl", "apply", "-f", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = proc.communicate(input=batch_manifest)
        if stderr and "error" in stderr.lower():
            print(f"       [!] Kubectl apply error: {stderr.strip()}")


# --- Cluster Control & Telemetry Extraction ---
def run_cmd(cmd, capture=True):
    if capture:
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return res.stdout.strip()
    subprocess.run(cmd, shell=True)
    return ""

def clear_namespace():
    print("   [+] Purging previous workload pods...")
    run_cmd("kubectl delete pods -l benchmark=alibaba-trace-eval -n default --wait=true --grace-period=0")
    print("   [+] Waiting 30s for kubelet allocatable state stabilisation...")
    time.sleep(30)

def hot_swap_extender(image_tag):
    print(f"   [+] Hot-swapping extender image: {image_tag}")
    run_cmd(f"kubectl set image deployment/agentic-kube-extender extender={image_tag} -n kube-system")
    run_cmd("kubectl rollout status deployment/agentic-kube-extender -n kube-system --timeout=300s")
    time.sleep(10)

def parse_k8s_cpu(cpu_str):
    if not cpu_str: return 0.0
    cpu_str = str(cpu_str)
    if cpu_str.endswith('m'): return float(cpu_str[:-1]) / 1000.0
    return float(cpu_str)

def parse_k8s_memory(mem_str):
    if not mem_str: return 0.0
    mem_str = str(mem_str)
    if mem_str.endswith('Mi'): return float(mem_str[:-2])
    if mem_str.endswith('Gi'): return float(mem_str[:-2]) * 1024.0
    if mem_str.endswith('Ki'): return float(mem_str[:-2]) / 1024.0
    return float(mem_str) / (1024.0 * 1024.0)

def extract_telemetry():
    raw_json = run_cmd("kubectl get pods -l benchmark=alibaba-trace-eval -n default -o json")
    if not raw_json:
        return {}
        
    try:
        pods = json.loads(raw_json).get("items", [])
    except Exception:
        return {}

    running, pending, restarts, spot_placements = 0, 0, 0, 0
    cpu_reserved, mem_reserved = 0.0, 0.0
    raw_latencies = []
    node_pod_counts = collections.defaultdict(int)
    node_allocations = collections.defaultdict(list)
    node_cpu_allocations = collections.defaultdict(float)
    
    min_create, max_sched = None, None
    fmt = "%Y-%m-%dT%H:%M:%SZ"

    for pod in pods:
        status = pod.get("status", {}).get("phase", "")
        for c in pod.get("status", {}).get("containerStatuses", []):
            restarts += c.get("restartCount", 0)

        if status == "Pending":
            pending += 1

        t_create_str = pod.get("metadata", {}).get("creationTimestamp")
        conditions = pod.get("status", {}).get("conditions", [])
        t_sched_str = next((c.get("lastTransitionTime") for c in conditions if c.get("type") == "PodScheduled" and c.get("status") == "True"), None)

        if t_create_str:
            try:
                t_create = datetime.strptime(t_create_str, fmt)
                if not min_create or t_create < min_create: min_create = t_create
                if t_sched_str:
                    t_sched = datetime.strptime(t_sched_str, fmt)
                    if not max_sched or t_sched > max_sched: max_sched = t_sched
                    lat = max((t_sched - t_create).total_seconds() * 1000.0, 10.0)
                    raw_latencies.append(lat)
            except Exception:
                pass

        if status == "Running":
            running += 1
            node = pod.get("spec", {}).get("nodeName", "")
            pod_cpu = sum(parse_k8s_cpu(c.get("resources", {}).get("requests", {}).get("cpu", "0")) for c in pod.get("spec", {}).get("containers", []))
            pod_mem = sum(parse_k8s_memory(c.get("resources", {}).get("requests", {}).get("memory", "0")) for c in pod.get("spec", {}).get("containers", []))
            
            cpu_reserved += pod_cpu
            mem_reserved += pod_mem

            if node:
                node_pod_counts[node] += 1
                node_cpu_allocations[node] += pod_cpu
                if "spot" in node.lower():
                    spot_placements += 1
                    
            svc = pod.get("metadata", {}).get("labels", {}).get("service_id")
            if svc and node:
                node_allocations[node].append(svc)

    total_collisions = sum(max(0, count - 1) for services in node_allocations.values() for count in collections.Counter(services).values())
    makespan_ms = (max_sched - min_create).total_seconds() * 1000.0 if (min_create and max_sched and max_sched > min_create) else 0.0

    return {
        "Running_Tasks": running,
        "Pending_Tasks": pending,
        "Total_Restarts": restarts,
        "CPU_Reserved_Cores": round(cpu_reserved, 2),
        "Memory_Reserved_MiB": round(mem_reserved, 2),
        "Makespan_ms": round(makespan_ms, 2),
        "CPU_Imbalance_Variance": round(statistics.variance(node_cpu_allocations.values()), 4) if len(node_cpu_allocations) > 1 else 0.0,
        "Spot_Ratio_Pct": round((spot_placements / max(1, running)) * 100.0, 2),
        "Collision_Rate_Pct": round((total_collisions / max(1, running)) * 100.0, 2),
        "Mean_Latency_ms": round(statistics.mean(raw_latencies), 2) if raw_latencies else 0.0,
        "P95_Latency_ms": round(float(np.percentile(raw_latencies, 95)), 2) if raw_latencies else 0.0,
        "P99_Latency_ms": round(float(np.percentile(raw_latencies, 99)), 2) if raw_latencies else 0.0,
        "Raw_Latencies_JSON": json.dumps(raw_latencies),
        "Node_Distribution_JSON": json.dumps(dict(node_pod_counts))
    }


if __name__ == "__main__":
    print("==========================================================================")
    print("  MULTI-SCENARIO PRODUCTION MARL SCHEDULER BENCHMARK MATRIX              ")
    print("==========================================================================")

    all_records = []
    
    for scenario in SCENARIOS:
        print(f"\n#################################################################")
        print(f"  STARTING WORKLOAD SCENARIO: {scenario}")
        print(f"#################################################################")
        
        for iteration in range(1, RUNS_PER_BASELINE + 1):
            print(f"\n--- [Scenario: {scenario}] Iteration {iteration}/{RUNS_PER_BASELINE} ---")
            
            for baseline_name, (target_sched, image_tag) in BASELINES.items():
                print(f"\n--> Baseline: {baseline_name} (Scheduler: {target_sched})")
                
                clear_namespace()
                if image_tag:
                    hot_swap_extender(image_tag)

                # Inject Workload
                if scenario == "Alibaba_Trace":
                    print(f"   [+] Injecting Alibaba Trace via existing generator...")
                    run_cmd(f"python alibaba_workload_generator_extreme.py --scheduler {target_sched} --tasks {DEFAULT_TASKS}", capture=False)
                else:
                    injector = LiveWorkloadInjector(scheduler_name=target_sched)
                    injector.stream_workload(scenario=scenario, total_tasks=DEFAULT_TASKS)

                print(f"   [+] Settle period: {SETTLE_TIME_SECONDS}s...")
                time.sleep(SETTLE_TIME_SECONDS)

                metrics = extract_telemetry()
                metrics.update({
                    "Scenario": scenario,
                    "Iteration": iteration,
                    "Scheduler": baseline_name
                })
                
                print(f"       -> Running: {metrics.get('Running_Tasks')} | Pending: {metrics.get('Pending_Tasks')}")
                print(f"       -> Makespan: {metrics.get('Makespan_ms', 0)/1000.0:.2f}s | Spot Ratio: {metrics.get('Spot_Ratio_Pct')}%")
                print(f"       -> Anti-Affinity Collisions: {metrics.get('Collision_Rate_Pct')}% | Imbalance σ²: {metrics.get('CPU_Imbalance_Variance')}")
                print(f"       -> Latency: Mean {metrics.get('Mean_Latency_ms')}ms | P95 {metrics.get('P95_Latency_ms')}ms | P99 {metrics.get('P99_Latency_ms')}ms")

                all_records.append(metrics)

    output_csv = "journal_comprehensive_benchmark_results.csv"
    pd.DataFrame(all_records).to_csv(output_csv, index=False)
    print(f"\n✅ All experimental runs concluded. Publication dataset exported to '{output_csv}'.")
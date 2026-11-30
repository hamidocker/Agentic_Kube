import time
import argparse
import numpy as np
import pandas as pd
from kubernetes import client, config
from concurrent.futures import ThreadPoolExecutor

def generate_extreme_alibaba_trace(num_tasks):
    """
    Synthesises a high-stress cloud-native workload with:
    - Multi-dimensional resource tension (CPU-heavy, Memory-heavy, Balanced)
    - Realistic GKE e2-standard-4 allocatable caps
    - Inter-pod anti-affinity groups
    - Dynamic Pareto runtimes to test cluster churn
    """
    np.random.seed(42)
    
    # 1. Thundering Herd: High arrival intensity (mean = 0.05s)
    inter_arrival_times = np.random.exponential(scale=0.05, size=num_tasks)
    
    # 2. Dynamic Task Lifetimes (Pareto: short-lived tasks vs long-lived batch jobs)
    # Runtimes vary between 30s and 600s
    durations = (np.random.pareto(a=1.2, size=num_tasks) + 1) * 30.0
    durations = np.clip(durations, 30, 600)
    
    # 3. Multi-Dimensional Workload Profiles (Alibaba Trace Heterogeneity)
    # 40% CPU-bound, 40% Memory-bound, 20% Balanced Elephant/Mice
    profile_choices = np.random.choice(['cpu_heavy', 'mem_heavy', 'balanced'], 
                                       size=num_tasks, 
                                       p=[0.40, 0.40, 0.20])
    
    cpu_cores = np.zeros(num_tasks)
    mem_gib = np.zeros(num_tasks)
    
    for i, profile in enumerate(profile_choices):
        if profile == 'cpu_heavy':
            # High CPU (1.5 - 3.2 cores), Low-to-medium Memory (0.5 - 2.0 GiB)
            cpu_cores[i] = np.random.uniform(1.5, 3.2)
            mem_gib[i] = np.random.uniform(0.5, 2.0)
        elif profile == 'mem_heavy':
            # Low CPU (0.1 - 0.5 cores), High Memory (4.0 - 11.0 GiB)
            cpu_cores[i] = np.random.uniform(0.1, 0.5)
            mem_gib[i] = np.random.uniform(4.0, 11.0)
        else:
            # Heavy-tail Pareto for both dimensions (Standard trace behavior)
            cpu_sample = (np.random.pareto(a=1.4) + 1) * 0.4
            cpu_cores[i] = np.clip(cpu_sample, 0.1, 3.2)
            mem_sample = (np.random.pareto(a=1.4) + 1) * 1.5
            mem_gib[i] = np.clip(mem_sample, 0.25, 11.0)

    # 4. Service Groupings for Soft Anti-Affinity (Spatial Diversity)
    job_ids = []
    current_job = 1
    tasks_in_current_job = 0
    target_tasks = np.random.randint(2, 6)
    
    for _ in range(num_tasks):
        job_ids.append(f"alibaba-svc-{current_job}")
        tasks_in_current_job += 1
        if tasks_in_current_job >= target_tasks:
            current_job += 1
            tasks_in_current_job = 0
            target_tasks = np.random.randint(2, 6)

    trace_df = pd.DataFrame({
        'task_id': range(num_tasks),
        'job_id': job_ids,
        'arrival_delta_sec': inter_arrival_times,
        'duration_sec': durations,
        'cpu_cores': cpu_cores,
        'mem_gib': mem_gib,
        'profile': profile_choices
    })
    
    return trace_df

def submit_pod_task(v1, pod_manifest, pod_name):
    """Submits pod without blocking the main injection loop."""
    try:
        v1.create_namespaced_pod(namespace="default", body=pod_manifest)
    except Exception as e:
        print(f"❌ Failed to submit {pod_name}: {e}")

def execute_extreme_trace_replay(scheduler_name, trace_df, enable_anti_affinity=True):
    try:
        config.load_kube_config()
    except Exception as e:
        print(f"❌ Failed to load kubeconfig: {e}")
        return

    v1 = client.CoreV1Api()
    
    print("\n==========================================================")
    print(f"🔥 INITIATING ALIBABA STRESS TEST: {len(trace_df)} TASKS")
    print(f"🎯 Target Scheduler: {scheduler_name}")
    print(f"🧩 Anti-Affinity Constraints: {'ENABLED' if enable_anti_affinity else 'DISABLED'}")
    print("==========================================================\n")
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=50) as executor:
        for index, row in trace_df.iterrows():
            # 1. Obey Poisson arrival timing
            time.sleep(row['arrival_delta_sec'])
            
            pod_name = f"task-{int(row['task_id'])}-{row['job_id']}"
            cpu_req = f"{int(row['cpu_cores'] * 1000)}m"
            mem_req = f"{int(row['mem_gib'] * 1024)}Mi"
            duration = int(row['duration_sec'])
            
            # 2. Build affinity rules (preferred anti-affinity across nodes for same service)
            affinity_spec = None
            if enable_anti_affinity:
                affinity_spec = client.V1Affinity(
                    pod_anti_affinity=client.V1PodAntiAffinity(
                        preferred_during_scheduling_ignored_during_execution=[
                            client.V1WeightedPodAffinityTerm(
                                weight=100,
                                pod_affinity_term=client.V1PodAffinityTerm(
                                    label_selector=client.V1LabelSelector(
                                        match_expressions=[
                                            client.V1LabelSelectorRequirement(
                                                key="service_id",
                                                operator="In",
                                                values=[row['job_id']]
                                            )
                                        ]
                                    ),
                                    topology_key="kubernetes.io/hostname"
                                )
                            )
                        ]
                    )
                )
            
            # 3. Construct Pod Spec
            pod_manifest = client.V1Pod(
                api_version="v1",
                kind="Pod",
                metadata=client.V1ObjectMeta(
                    name=pod_name,
                    labels={
                        "service_id": row['job_id'],
                        "profile": row['profile'],
                        "benchmark": "alibaba-trace-eval"
                    }
                ),
                spec=client.V1PodSpec(
                    scheduler_name=scheduler_name,
                    affinity=affinity_spec,
                    restart_policy="Never",
                    containers=[
                        client.V1Container(
                            name="workload-runner",
                            image="busybox:1.36",
                            command=["sh", "-c", f"sleep {duration}"],
                            resources=client.V1ResourceRequirements(
                                requests={"cpu": cpu_req, "memory": mem_req},
                                limits={"cpu": cpu_req, "memory": mem_req}
                            )
                        )                     # <--- Correctly closed with parenthesis
                    ]                         # <--- Correctly closed list
                )
            )
            
            # 4. Asynchronous submission
            executor.submit(submit_pod_task, v1, pod_manifest, pod_name)
            
            if (index + 1) % 25 == 0 or (index + 1) == len(trace_df):
                print(f"   -> [{time.time() - start_time:.2f}s] Injected {index + 1}/{len(trace_df)} workloads...")

    print(f"\n🎉 Workload injection complete! Total elapsed time: {time.time() - start_time:.2f}s\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="High-Stress Multi-Dimensional Alibaba Trace Generator")
    parser.add_argument("--scheduler", type=str, required=True, 
                        help="Target scheduler name (e.g., default-scheduler or mappo-scheduler)")
    parser.add_argument("--tasks", type=int, default=200, 
                        help="Number of tasks to generate (Default: 200 for 24-vCPU cluster)")
    parser.add_argument("--no-affinity", action="store_true", 
                        help="Disable pod anti-affinity constraints")
    
    args = parser.parse_args()
    
    print(f"📊 Synthesising {args.tasks} multi-dimensional trace tasks...")
    trace_data = generate_extreme_alibaba_trace(args.tasks)
    trace_data.to_csv(f"alibaba_trace_{args.tasks}tasks.csv", index=False)
    
    execute_extreme_trace_replay(
        scheduler_name=args.scheduler, 
        trace_df=trace_data, 
        enable_anti_affinity=(not args.no_affinity)
    )
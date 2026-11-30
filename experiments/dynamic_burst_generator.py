import time
import math
import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from kubernetes import client, config

def submit_pod_task(v1, pod_name, service_id, cpu_req, mem_req, scheduler_name):
    """Background task to push HTTP requests without blocking the dynamic timer."""
    pod_manifest = client.V1Pod(
        api_version="v1",
        kind="Pod",
        metadata=client.V1ObjectMeta(
            name=pod_name,
            labels={"service_id": service_id, "benchmark": "dynamic-burst"}
        ),
        spec=client.V1PodSpec(
            scheduler_name=scheduler_name,
            containers=[
                client.V1Container(
                    name="burst-task",
                    image="nginx:alpine",
                    resources=client.V1ResourceRequirements(
                        requests={"cpu": cpu_req, "memory": mem_req}
                    )
                )
            ]
        )
    )
    try:
        v1.create_namespaced_pod(namespace="default", body=pod_manifest)
    except Exception as e:
        print(f"❌ Failed: {pod_name} - {e}")

def run_dynamic_burst(scheduler_name, total_duration_sec=120):
    config.load_kube_config()
    v1 = client.CoreV1Api()
    
    print(f"\n🌊 INITIATING DYNAMIC BURST EVALUATION for {scheduler_name}")
    print("Phase 1: Steady State -> Phase 2: Exponential Surge -> Phase 3: Recovery\n")
    
    start_time = time.time()
    task_count = 0
    
    with ThreadPoolExecutor(max_workers=50) as executor:
        while True:
            elapsed = time.time() - start_time
            if elapsed > total_duration_sec:
                break
                
            # Mathematical curve to simulate an exponential traffic spike
            # Spikes severely around the midpoint of the total duration
            midpoint = total_duration_sec / 2
            spike_intensity = math.exp(-0.1 * abs(elapsed - midpoint))
            
            # Base delay is 2.0s, drops down to 0.05s during the peak burst
            current_delay = max(0.05, 2.0 - (1.95 * spike_intensity))
            
            # Generate fluctuating resource requirements
            cpu_req = f"{random.randint(100, 1500)}m"
            mem_req = f"{random.randint(256, 2048)}Mi"
            service_id = f"svc-{random.randint(1, 10)}"
            
            pod_name = f"burst-task-{task_count}"
            
            executor.submit(submit_pod_task, v1, pod_name, service_id, cpu_req, mem_req, scheduler_name)
            
            if task_count % 20 == 0:
                print(f"[{elapsed:.1f}s] Injecting pods... Current Arrival Rate: {1/current_delay:.1f} pods/sec")
                
            task_count += 1
            time.sleep(current_delay)

    print(f"\n🎉 Burst complete! Injected {task_count} pods over {total_duration_sec} seconds.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler", type=str, required=True)
    parser.add_argument("--duration", type=int, default=120, help="Total duration of the burst wave in seconds")
    args = parser.parse_args()
    
    run_dynamic_burst(args.scheduler, args.duration)
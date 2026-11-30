# Agentic-Kube: A Graph-Enhanced Multi-Agent Reinforcement Learning Framework for Multi-Objective Kubernetes Scheduling

Official code, deployment manifests, and experimental telemetry for **Agentic-Kube**, a cooperative multi-agent reinforcement learning (MARL) framework for Kubernetes pod placement. Agentic-Kube decomposes multi-objective scheduling across three utility sub-agents (Spot cost minimisation, microservice anti-affinity isolation, and vector resource balancing) using a two-layer bipartite Graph Convolutional Network (GCN), a monotonic QMIX value factorisation mixer, deterministic CPU and memory feasibility masking, and plurality consensus voting with cost tie-breaking.

## Architecture Overview

- **State Representation (`src/models.py`, `src/utils.py`):** Encodes physical nodes and active pods as a bipartite graph processed by a two-layer GCN (`ClusterGCN`) with batch normalisation and mean pooling into a 128-dimensional global embedding.
- **Tripartite Multi-Agent Policy (`src/environment.py`, `src/train.py`):** Coordinates three sub-agents (`cost_agent`, `ft_agent`, and `util_agent`) trained under Centralised Training with Decentralised Execution (CTDE) via Ray RLlib QMIX.
- **Feasibility Masking and Consensus (`src/extender.py`):** Filters candidate hosts by allocatable CPU and memory capacity, defers placement by returning an empty `HostPriorityList` when the feasible set is empty, and resolves sub-agent proposals through plurality voting with lowest-cost tie-breaking.
- **Control-Plane Integration (`deploy/`):** Runs as a containerised FastAPI `/prioritize` Kubernetes Scheduler Extender inside `kube-system` downstream of native Kubernetes `Filter` predicates.

## Repository Structure

```text
agentic-kube/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/                                                 # Core framework, baseline trainers, and FastAPI webhooks
│   ├── __init__.py
│   ├── models.py                                        # Two-layer bipartite ClusterGCN encoder
│   ├── environment.py                                   # PettingZoo multi-agent Kubernetes scheduling environment
│   ├── utils.py                                         # Graph construction, parsing, and Ray model loader
│   ├── train.py                                         # Ray RLlib offline QMIX training (1,000 iterations)
│   ├── train_ppo_baseline.py                            # Single-Agent PPO baseline trainer
│   ├── train_mappo.py                                   # Multi-Agent PPO (MAPPO) baseline trainer
│   ├── extract_weight.py                                # Ray RLlib checkpoint extraction utility
│   ├── extender.py                                      # Agentic-Kube FastAPI /prioritize webhook
│   ├── ppo_extender.py                                  # Single-Agent PPO webhook
│   ├── mappo_extender.py                                # MAPPO webhook
│   └── nsga2_extender.py                                # NSGA-II evolutionary reference webhook
├── experiments/                                         # Workload injectors, benchmarks, ablations, plotting
│   ├── alibaba_workload_generator_extreme.py            # Live GKE Alibaba trace generator and injector
│   ├── dynamic_burst_generator.py                       # Diurnal and Pareto flash-crowd workload injector
│   ├── run_benchmark_suite.py                           # Automated 3-scenario live GKE benchmark runner
│   ├── macro_comprehensive_benchmark.py                 # 50 to 1,000-node offline static benchmark
│   ├── macro_comprehensive_benchmark_online_adaptive.py # 50 to 1,000-node online adaptive streaming benchmark
│   ├── run_ablation_study.py                            # 5-variant controlled ablation study (Table 5)
│   ├── visualisation.py                                 # Regenerates publication figures from CSV telemetry
│   └── test_extender.py                                 # Local /prioritize webhook smoke test
├── deploy/                                              # Container build and Kubernetes control-plane manifests
│   ├── Dockerfile                                       # CPU-only PyTorch runtime image
│   ├── deployment.yaml                                  # Extender Deployment, Service, and scheduler ConfigMap
│   ├── custom-scheduler.yaml                            # Secondary kube-scheduler Deployment and RBAC
│   ├── test-workload.yaml                               # Sample pod targeting agentic-kube-scheduler
│   └── cluster_setup.sh                                 # GKE provisioning and deployment script
└── results/                                             # Reproducible CSV telemetry reported in the paper
    ├── alibaba_trace_200tasks.csv                       # 200-task heterogeneous Alibaba trace
    ├── final_evaluation_matrix.csv                      # Live 8-node GKE summary evaluation matrix (Table 2)
    ├── journal_comprehensive_benchmark_results.csv      # Raw GKE run telemetry used by visualisation.py
    ├── macro_comprehensive_benchmark_results_offline.csv # 75-run offline static macro-scale results (Table 4)
    ├── macro_comprehensive_benchmark_results_online.csv  # 75-run online adaptive macro-scale results (Table 4)
    └── ablation_study_results.csv                       # 30-run 5-variant ablation telemetry (Table 5)
```

## Prerequisites and Installation

### Hardware and Software Environment
All local offline training, macro-scale simulation runs, and controlled ablations were executed strictly on CPU threads without GPU acceleration (Dell Latitude 7350, Intel Core Ultra 5 125U, 12 cores / 14 logical processors, 16 GB RAM, Windows 11 Enterprise) to match the CPU-only execution profile of the containerised Kubernetes webhook.

Key pinned dependencies (`requirements.txt`):
- Python 3.10+
- `torch==2.2.2+cpu` and `torch-geometric>=2.3.0`
- `ray[rllib]==2.7.0`, `pettingzoo>=1.24.0`, and `gymnasium>=0.28.1,<0.29.0`
- `fastapi>=0.103.1` and `uvicorn[standard]>=0.23.2`
- `numpy>=1.24.0,<2.0.0`, `pandas>=2.0.0`, `matplotlib`, `seaborn`, and `kubernetes` (for live cluster injection)

### Local Setup

```bash
git clone [https://github.com/](https://github.com/)<YOUR_GITHUB_USERNAME>/agentic-kube.git
cd agentic-kube

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

For live GKE deployment, also install `gcloud` CLI, `kubectl`, and the Python Kubernetes client (`pip install kubernetes requests`).

## Offline Policy Training

Modules inside `src/` import sibling modules directly (`from models import ...`, `from environment import ...`), so set `PYTHONPATH=src` when launching scripts from the repository root.

### Linux / macOS
```bash
# 1. Train Agentic-Kube (QMIX: 1,000 iterations, batch size 32, lr=5e-4, mixing_embed_dim=64)
PYTHONPATH=src python src/train.py

# 2. Train Single-Agent PPO baseline (saves weights to ppo_baseline.pt)
PYTHONPATH=src python src/train_ppo_baseline.py

# 3. Train MAPPO baseline (saves checkpoints under ./mappo_results)
PYTHONPATH=src python src/train_mappo.py
```

### Windows PowerShell
```powershell
$env:PYTHONPATH = "src"
python src/train.py
python src/train_ppo_baseline.py
python src/train_mappo.py
```

### Expected Checkpoint Paths
- **Agentic-Kube (`src/extender.py`):** expects a Ray RLlib QMIX checkpoint at `./deployment_model`.
- **Single-Agent PPO (`src/ppo_extender.py`):** expects PyTorch weights at `./ppo_baseline.pt`.
- **MAPPO (`src/mappo_extender.py`):** expects the extracted policy checkpoint under `./mappo_results/checkpoint_000001`. If migrating checkpoints across NumPy or `cloudpickle` versions, run `PYTHONPATH=src python src/extract_weight.py`.
- **NSGA-II (`src/nsga2_extender.py`):** online evolutionary solver; requires no pre-trained weights.

Pre-trained checkpoints are excluded from Git history due to binary size limits and are provided via GitHub Releases. Download and unpack them into the repository root before building container images.

## Local Smoke Testing of the FastAPI Extender

Start the Agentic-Kube webhook locally and test the `/prioritize` endpoint against a mock Kubernetes payload:

```bash
# Terminal 1: launch webhook on port 8000
PYTHONPATH=src uvicorn extender:app --host 127.0.0.1 --port 8000

# Terminal 2: send mock /prioritize request
python experiments/test_extender.py
```

## Reproducing Paper Experiments

### 1. Component-Wise Ablation Study (Section 7.4, Table 5)
Evaluates five controlled variants (`Full_Agentic_Kube`, `Matched_Single_Agent_GCN`, `wo_GCN_MLP_QMIX`, `wo_QMIX_VDN_Mixer`, and `wo_Cost_TieBreak_Uniform`) under an identical 1,000-step budget (`lr=0.001`, training seed `101`) across simulated 8-node (200 tasks) and 500-node (1,137 tasks) topologies over test seeds `{42, 43, 44}`:

```bash
python -m experiments.run_ablation_study
```

Output is saved to `results/ablation_study_results.csv`.

### 2. Macro-Scale Scalability Benchmarks: 50 to 1,000 Nodes (Section 7.3, Table 4, Figures 6 and 7)
Runs 75 evaluations per regime (5 schedulers x 5 cluster scales `[50, 100, 250, 500, 1000]` x 3 independent seeds `{42, 43, 44}` at a 65% target cluster load factor):

```bash
# Offline static policy regime (frozen weights, grad = 0)
python experiments/macro_comprehensive_benchmark.py

# Online adaptive streaming regime (mini-batch gradient updates every 32 steps, grad != 0)
python experiments/macro_comprehensive_benchmark_online_adaptive.py
```

Saved telemetry corresponds to:
- `results/macro_comprehensive_benchmark_results_offline.csv`
- `results/macro_comprehensive_benchmark_results_online.csv`

### 3. Live 8-Node Heterogeneous GKE Deployment (Section 6.1, Section 7.1, Table 2)

Before deploying to Google Cloud Platform, replace `<YOUR_GCP_PROJECT_ID>` in `deploy/cluster_setup.sh`, `deploy/deployment.yaml`, and `experiments/run_benchmark_suite.py`.

#### Step A: Provision GKE Cluster and Deploy Agentic-Kube
```bash
export PROJECT_ID="<YOUR_GCP_PROJECT_ID>"
export REGION="us-central1"
export CLUSTER_NAME="agentic-kube-cluster"

bash deploy/cluster_setup.sh
```

Verify that both the secondary Kubernetes scheduler and the FastAPI extender are running in `kube-system`:
```bash
kubectl get pods -n kube-system
kubectl logs -n kube-system -l app=agentic-kube-extender --tail=50 -f
kubectl logs -n kube-system -l component=scheduler --tail=50 -f
```

#### Step B: Run Individual Workload Injectors
Clean the `default` namespace between runs and inject workloads targeting either `default-scheduler` or `agentic-kube-scheduler`:

```bash
# Clean previous evaluation pods
kubectl delete pods -l benchmark=alibaba-trace-eval -n default

# 1. Heterogeneous 200-task Alibaba trace (seed=42)
python experiments/alibaba_workload_generator_extreme.py \
  --scheduler agentic-kube-scheduler \
  --tasks 200

# 2. Diurnal / dynamic burst workload (120 s duration)
python experiments/dynamic_burst_generator.py \
  --scheduler agentic-kube-scheduler \
  --duration 120
```

#### Step C: Run the Full Automated Live GKE Benchmark Suite
To execute all three workload scenarios (`Alibaba_Trace`, `Diurnal_Microservices`, and `Flash_Crowd_Bursts`) across all five schedulers for 3 independent runs each (45 physical runs):

```bash
python experiments/run_benchmark_suite.py
```

#### Step D: Hot-Swapping Baseline Extender Containers
Because the secondary scheduler (`agentic-kube-scheduler`) routes `/prioritize` requests to the internal service `agentic-kube-extender.kube-system.svc.cluster.local:8000`, baselines can be swapped without reconfiguring `kube-scheduler`:

1. Update the final `CMD` line in `deploy/Dockerfile` to the target FastAPI app:
   - Agentic-Kube: `CMD ["uvicorn", "extender:app", "--host", "0.0.0.0", "--port", "8000"]`
   - Single-Agent PPO: `CMD ["uvicorn", "ppo_extender:app", "--host", "0.0.0.0", "--port", "8000"]`
   - MAPPO: `CMD ["uvicorn", "mappo_extender:app", "--host", "0.0.0.0", "--port", "8000"]`
   - NSGA-II: `CMD ["uvicorn", "nsga2_extender:app", "--host", "0.0.0.0", "--port", "8000"]`
2. Build and push the image via Google Cloud Build:
   ```bash
   gcloud builds submit --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/agentic-kube-repo/<extender-name>:<tag>" -f deploy/Dockerfile .
   ```
3. Update the container `image:` field in `deploy/deployment.yaml` and apply the rolling update:
   ```bash
   kubectl apply -f deploy/deployment.yaml
   kubectl rollout status deployment/agentic-kube-extender -n kube-system
   ```

### 4. Regenerating Publication Plots
Ensure `experiments/visualisation.py` points to `results/journal_comprehensive_benchmark_results.csv`, then run:

```bash
python experiments/visualisation.py
```

## Cluster Teardown

To avoid ongoing Google Cloud charges after live experiments complete:

```bash
kubectl delete -f deploy/test-workload.yaml --ignore-not-found
kubectl delete -f deploy/custom-scheduler.yaml --ignore-not-found
kubectl delete -f deploy/deployment.yaml --ignore-not-found
gcloud container clusters delete "${CLUSTER_NAME}" --project "${PROJECT_ID}" --region "${REGION}" --quiet
```

## Summary of Key Empirical Results

- **Live 8-Node GKE Cluster (Table 2, 45 runs):** Reduces diurnal anti-affinity collisions to `7.11 +/- 0.85%` (53.0% relative reduction against Default Kubernetes) and achieves a `65.15 +/- 1.20%` Spot allocation ratio on Alibaba traces with zero post-binding Kubelet `OutOfcpu` or `OutOfmemory` rejections.
- **1,000-Node Macro-Scale Benchmarks (Table 4, 75 runs per regime):**
  - *Offline Static (`grad = 0`):* `73.65 +/- 0.53%` Spot ratio, `17.99 +/- 0.38%` collisions, `0.048 +/- 0.024` CPU variance, `16.69 +/- 2.34 ms` mean latency (`30.51 +/- 18.30 ms` P99).
  - *Online Adaptive (`grad != 0`):* `91.53 +/- 11.22%` Spot ratio, `19.06 +/- 9.35%` collisions, `0.930 +/- 0.431` CPU variance, `22.65 +/- 9.66 ms` mean latency (`64.51 +/- 48.25 ms` P99).
- **Controlled Ablations (Table 5, 500-node simulated topology):** Full Agentic-Kube maintains `0.00%` anti-affinity collisions while cutting inter-node CPU variance by `64.1%` relative to the Matched Single-Agent GCN controller (`3.57 +/- 0.58` vs. `9.96 +/- 0.07`).

## Citation

If you use this repository or its datasets in your work, please cite:

```bibtex
@article{hamzeh2026agentickube,
  title   = {Agentic-Kube: A Graph-Enhanced Multi-Agent Reinforcement Learning Framework for Multi-Objective Kubernetes Scheduling},
  author  = {Hamzeh, Hamed},
  journal = {Computer Communications},
  year    = {2026},
  note    = {Under revision}
}
```

## Licence

This project is distributed under the MIT Licence. See `LICENSE` for details.
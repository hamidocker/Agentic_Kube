#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Agentic-Kube: Heterogeneous GKE Cluster Setup & Scheduler Extender Deployment
# ==============================================================================
# Replace placeholders before running, or export them in your shell environment.

PROJECT_ID="${PROJECT_ID:-<YOUR_GCP_PROJECT_ID>}"
REGION="${REGION:-us-central1}"
CLUSTER_NAME="${CLUSTER_NAME:-agentic-kube-cluster}"
ARTIFACT_REPO="${ARTIFACT_REPO:-agentic-kube-repo}"
IMAGE_TAG="${IMAGE_TAG:-v10}"

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${ARTIFACT_REPO}/extender:${IMAGE_TAG}"

echo "[1/5] Creating heterogeneous regional GKE cluster (${CLUSTER_NAME} in${REGION})..."
gcloud container clusters create "${CLUSTER_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --num-nodes 1 \
  --machine-type e2-standard-4 \
  --disk-type pd-standard \
  --disk-size 50 \
  --enable-autoscaling --min-nodes 1 --max-nodes 2 \
  --cluster-version latest

echo "[2/5] Adding preemptible Spot node pool..."
gcloud container node-pools create spot-pool \
  --project "${PROJECT_ID}" \
  --cluster "${CLUSTER_NAME}" \
  --region "${REGION}" \
  --machine-type e2-standard-4 \
  --spot \
  --num-nodes 1 \
  --disk-type pd-standard \
  --disk-size 50 \
  --enable-autoscaling --min-nodes 0 --max-nodes 3

echo "[3/5] Fetching kubeconfig credentials..."
gcloud container clusters get-credentials "${CLUSTER_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}"

echo "[4/5] Building and pushing CPU-optimised Agentic-Kube extender image..."
gcloud builds submit \
  --project "${PROJECT_ID}" \
  --tag "${IMAGE_URI}" \
  -f deploy/Dockerfile .

echo "[5/5] Deploying extender, custom kube-scheduler, and smoke-test pod..."
kubectl apply -f deploy/deployment.yaml
kubectl apply -f deploy/custom-scheduler.yaml
kubectl apply -f deploy/test-workload.yaml

echo "Deployment complete. Inspect scheduler and extender logs with:"
echo "  kubectl get pods -n kube-system"
echo "  kubectl logs -n kube-system -l app=agentic-kube-extender -f"
echo "  kubectl logs -n kube-system -l component=scheduler -f"

# ------------------------------------------------------------------------------
# Optional: Hot-swap baseline extenders (update CMD in deploy/Dockerfile and
# image URI in deploy/deployment.yaml before applying)
# ------------------------------------------------------------------------------
# PPO:     gcloud builds submit --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/${ARTIFACT_REPO}/ppo-extender:v4" -f deploy/Dockerfile .
# MAPPO:   gcloud builds submit --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/${ARTIFACT_REPO}/mappo-extender:v3" -f deploy/Dockerfile .
# NSGA-II: gcloud builds submit --tag "${REGION}-docker.pkg.dev/${PROJECT_ID}/${ARTIFACT_REPO}/nsga2-extender:v2" -f deploy/Dockerfile .
#
# Cleanup when finished:
#   kubectl delete -f deploy/test-workload.yaml
#   kubectl delete -f deploy/custom-scheduler.yaml
#   kubectl delete -f deploy/deployment.yaml
#   gcloud container clusters delete "${CLUSTER_NAME}" --project "${PROJECT_ID}" --region "${REGION}" --quiet
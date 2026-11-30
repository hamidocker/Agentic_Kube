import requests
import json

def test_prioritize_endpoint():
    # URL of your local FastAPI server
    url = "http://127.0.0.1:8000/prioritize"

    # Mock payload mimicking the Kubernetes Scheduler API
    mock_payload = {
        "Pod": {
            "metadata": {
                "name": "data-worker-pod",
                "namespace": "default"
            },
            "spec": {
                "priority": 2,
                "containers": [
                    {
                        "name": "main-container",
                        "resources": {
                            "requests": {
                                "cpu": "2000m",   # 2.0 Cores
                                "memory": "4Gi"   # 4096 MiB
                            }
                        }
                    }
                ]
            }
        },
        "Nodes": {
            "Items": [
                {
                    "metadata": {"name": "gke-node-01-cheap-spot"},
                    "status": {
                        "allocatable": {
                            "cpu": "4",       # 4.0 Cores
                            "memory": "16Gi"  # 16384 MiB
                        }
                    }
                },
                {
                    "metadata": {"name": "gke-node-02-expensive-ondemand"},
                    "status": {
                        "allocatable": {
                            "cpu": "8",       # 8.0 Cores
                            "memory": "32Gi"  # 32768 MiB
                        }
                    }
                },
                {
                    "metadata": {"name": "gke-node-03-full"},
                    "status": {
                        "allocatable": {
                            "cpu": "500m",    # 0.5 Cores (Too small for the pod)
                            "memory": "1Gi"   # 1024 MiB (Too small for the pod)
                        }
                    }
                }
            ]
        }
    }

    print("Sending mock Kubernetes payload to the RLlib Extender...")
    
    try:
        response = requests.post(url, json=mock_payload)
        response.raise_for_status()
        
        print("\n✅ Success! Received scoring from QMIX Agents:")
        print(json.dumps(response.json(), indent=2))
        
    except requests.exceptions.ConnectionError:
        print("\n❌ Connection Error: Is the FastAPI server running on port 8000?")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")

if __name__ == "__main__":
    test_prioritize_endpoint()
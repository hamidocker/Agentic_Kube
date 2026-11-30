import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

class ClusterGCN(nn.Module):
    """
    Two-layer Graph Convolutional Network (GCN) with mean pooling
    to extract topological embeddings from heterogeneous Kubernetes cluster states.
    """
    def __init__(self, node_in_dim=8, hidden_dim=64, embedding_dim=128):
        super(ClusterGCN, self).__init__()
        self.conv1 = GCNConv(node_in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.conv2 = GCNConv(hidden_dim, embedding_dim)
        self.bn2 = nn.BatchNorm1d(embedding_dim)

    def forward(self, x, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        # Message passing layer 1
        h = self.conv1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        
        # Message passing layer 2
        h = self.conv2(h, edge_index)
        h = self.bn2(h)
        h = F.relu(h)
        
        # Global topological readout
        graph_embedding = global_mean_pool(h, batch)
        return graph_embedding

# Global instantiated feature extractor (8-dimensional node attributes)
gcn_model = ClusterGCN(node_in_dim=8, hidden_dim=64, embedding_dim=128)
gcn_model.eval()
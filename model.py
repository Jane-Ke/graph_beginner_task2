# model.py
# 2025-07-31
# model.py
# 实现GCN, GAT, GraphSAGE, GIN模型

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv

class LinkPredictionModel(torch.nn.Module):
    """
    Link prediction model with various GNN architectures.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, model_type='GCN'):
        """
        Initialize the link prediction model.
        
        Args:
            in_channels (int): Number of input features
            hidden_channels (int): Number of hidden channels
            out_channels (int): Number of output channels
            model_type (str): Type of GNN model (GCN, GAT, GraphSAGE, GIN)
        """
        super().__init__()
        self.model_type = model_type

        if model_type == 'GCN':
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, out_channels)
        elif model_type == 'GAT':
            self.conv1 = GATConv(in_channels, hidden_channels)
            self.conv2 = GATConv(hidden_channels, out_channels)
        elif model_type == 'GraphSAGE':
            self.conv1 = SAGEConv(in_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, out_channels)
        elif model_type == 'GIN':
            self.nn1 = torch.nn.Sequential(
                torch.nn.Linear(in_channels, hidden_channels),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_channels, hidden_channels)
            )
            self.nn2 = torch.nn.Sequential(
                torch.nn.Linear(hidden_channels, out_channels),
                torch.nn.ReLU(),
                torch.nn.Linear(out_channels, out_channels)
            )
            self.conv1 = GINConv(self.nn1)
            self.conv2 = GINConv(self.nn2)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        self.convs = torch.nn.ModuleList()
        if model_type == 'GIN':
            self.convs.append(self.conv1)
            self.convs.append(self.conv2)
        else:
            self.convs.append(self.conv1)
            self.convs.append(self.conv2)

        self.reset_parameters()

    def reset_parameters(self):
        """Reset model parameters."""
        if self.model_type != 'GIN':
            self.conv1.reset_parameters()
            self.conv2.reset_parameters()
        else:
            for layer in self.nn1:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()
            for layer in self.nn2:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()

    def encode(self, x, edge_index):
        """
        Encode node features using GNN layers.
        
        Args:
            x (Tensor): Node features
            edge_index (Tensor or list): Edge indices
            
        Returns:
            Tensor: Encoded node representations
        """
        if isinstance(edge_index, list):
            for i, (edge_index_layer, _, size) in enumerate(edge_index):
                x_target = x[:size[1]]
                if self.model_type == 'GIN':
                    x = self.convs[i]((x, x_target), edge_index_layer)
                else:
                    x = self.convs[i](x, edge_index_layer)
                if i != len(self.convs) - 1:
                    x = F.relu(x)
                    x = F.dropout(x, p=0.5, training=self.training)
        else:
            if self.model_type == 'GIN':
                x = self.conv1(x, edge_index)
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
                x = self.conv2(x, edge_index)
            else:
                x = self.conv1(x, edge_index)
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
                x = self.conv2(x, edge_index)

        return x

    def decode(self, z, edge_label_index):
        """
        Decode edge predictions from node embeddings.
        
        Args:
            z (Tensor): Node embeddings
            edge_label_index (Tensor): Edge indices to predict
            
        Returns:
            Tensor: Edge predictions
        """
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

    def decode_all(self, z):
        """
        Decode all possible edges from node embeddings.
        
        Args:
            z (Tensor): Node embeddings
            
        Returns:
            Tensor: Predicted adjacency matrix
        """
        prob_adj = z @ z.t()
        return (prob_adj > 0).nonzero(as_tuple=False).t()
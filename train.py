# train.py
# 2025-08-01
# Implementation of link prediction training functions
import torch
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score

def train_full_graph(model, train_data, optimizer, criterion, device):
    """
    Train model on full graph.
    
    Args:
        model (LinkPredictionModel): The model to train
        train_data: Training data
        optimizer: Optimizer
        criterion: Loss function
        device: Computing device
        
    Returns:
        float: Training loss
    """
    model.train()
    optimizer.zero_grad()

    z = model.encode(train_data.x.to(device), train_data.edge_index.to(device))

    pos_edge_index = train_data.edge_label_index
    neg_edge_index = negative_sampling(
        edge_index=train_data.edge_index,
        num_nodes=train_data.num_nodes,
        num_neg_samples=pos_edge_index.size(1)
    )

    pos_out = model.decode(z, pos_edge_index.to(device))
    neg_out = model.decode(z, neg_edge_index.to(device))
    out = torch.cat([pos_out, neg_out])
    target = torch.cat([
        torch.ones_like(pos_out),
        torch.zeros_like(neg_out)
    ]).to(device)

    loss = criterion(out, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return loss.item()

def train_sampled_graph(model, train_loader, optimizer, criterion, device):
    """
    Train model on sampled subgraphs.
    
    Args:
        model (LinkPredictionModel): The model to train
        train_loader: DataLoader for sampled subgraphs
        optimizer: Optimizer
        criterion: Loss function
        device: Computing device
        
    Returns:
        float: Average training loss
    """
    model.train()
    total_loss = 0
    total_samples = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Encode node representations
        z = model.encode(batch.x, batch.edge_index)

        # Calculate number of samples in current batch
        if hasattr(batch, 'edge_label_index'):
            num_samples = batch.edge_label_index.size(1)
        else:
            num_samples = batch.edge_index.size(1) * 2

        # Check if batch contains edge_label attribute
        if hasattr(batch, 'edge_label') and hasattr(batch, 'edge_label_index'):
            # Extract positive and negative samples from batch
            pos_edge_index = batch.edge_label_index[:, batch.edge_label == 1]
            neg_edge_index = batch.edge_label_index[:, batch.edge_label == 0]
        else:
            # If edge_label is not provided, generate negative samples manually
            pos_edge_index = batch.edge_index
            neg_edge_index = negative_sampling(
                edge_index=batch.edge_index,
                num_nodes=batch.num_nodes,
                num_neg_samples=pos_edge_index.size(1)
            )

        # Decode and calculate loss
        pos_out = model.decode(z, pos_edge_index)
        neg_out = model.decode(z, neg_edge_index)
        out = torch.cat([pos_out, neg_out])
        target = torch.cat([
            torch.ones_like(pos_out),
            torch.zeros_like(neg_out)
        ]).to(device)

        loss = criterion(out, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * num_samples
        total_samples += num_samples

    return total_loss / total_samples

@torch.no_grad()
def test(model, data, device):
    """
    Evaluate model performance.
    
    Args:
        model (LinkPredictionModel): The model to evaluate
        data: Test data
        device: Computing device
        
    Returns:
        tuple: (accuracy, auc)
    """
    model.eval()

    # Encode node representations
    z = model.encode(data.x.to(device), data.edge_index.to(device))

    # Extract positive and negative samples from test set
    if hasattr(data, 'edge_label_index') and hasattr(data, 'edge_label'):
        pos_edge_index = data.edge_label_index[:, data.edge_label == 1]
        neg_edge_index = data.edge_label_index[:, data.edge_label == 0]
    else:
        # If edge_label_index is not provided, generate test samples
        pos_edge_index = data.edge_index
        neg_edge_index = negative_sampling(
            edge_index=data.edge_index,
            num_nodes=data.num_nodes,
            num_neg_samples=pos_edge_index.size(1)
        )

    # Calculate predictions
    pos_out = model.decode(z, pos_edge_index.to(device))
    neg_out = model.decode(z, neg_edge_index.to(device))

    # Calculate accuracy and AUC
    y_pred = torch.cat([pos_out, neg_out]).sigmoid()
    y_true = torch.cat([
        torch.ones_like(pos_out),
        torch.zeros_like(neg_out)
    ]).to(device)

    y_pred_class = (y_pred > 0.5).float()
    accuracy = (y_pred_class == y_true).float().mean().item()
    auc = roc_auc_score(y_true.cpu().numpy(), y_pred.cpu().numpy())

    return accuracy, auc
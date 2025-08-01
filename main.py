# main.py
# 2025-08-01
# Main function for link prediction experiments
import time
import torch
from torch_geometric.loader import LinkNeighborLoader

from read_data import load_dataset
from model import LinkPredictionModel
from train import train_full_graph, train_sampled_graph, test
from utils import plot_training_curves, visualize_results

def run_experiment():
    """
    Run link prediction experiments on multiple datasets and models.
    
    Returns:
        dict: Experiment results
    """
    datasets = ['Cora', 'Citeseer']
    models = ['GCN', 'GAT', 'GraphSAGE', 'GIN']
    epochs = 100
    hidden_channels = 128

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    results = {}
    training_history = {}

    for dataset_name in datasets:
        print(f"\n===========================================================")
        print(f"Starting link prediction experiment on dataset {dataset_name}")

        dataset, train_data, val_data, test_data = load_dataset(dataset_name)
        in_channels = dataset.num_node_features
        out_channels = hidden_channels

        results[dataset_name] = {}
        training_history[dataset_name] = {}

        for model_type in models:
            print(f"\n==============================")
            print(f"Current model: {model_type}")

            # Initialize models
            full_model = LinkPredictionModel(in_channels, hidden_channels, out_channels, model_type).to(device)
            sampled_model = LinkPredictionModel(in_channels, hidden_channels, out_channels, model_type).to(device)

            # Define optimizer and loss function
            full_optimizer = torch.optim.Adam(full_model.parameters(), lr=0.0005)
            sampled_optimizer = torch.optim.Adam(sampled_model.parameters(), lr=0.0005)
            criterion = torch.nn.BCEWithLogitsLoss()

            # Create subgraph sampler
            train_loader = LinkNeighborLoader(
                data=train_data,
                num_neighbors=[15, 10],
                batch_size=4096,
                shuffle=True
            )

            # Full graph training
            print(f"\n----- Full Graph Training -----")
            best_full_acc = 0
            full_start_time = time.time()
            
            # Record training history
            full_train_losses = []
            full_train_accs = []
            full_test_accs = []
            full_test_aucs = []

            for epoch in range(1, epochs + 1):
                loss = train_full_graph(full_model, train_data, full_optimizer, criterion, device)
                test_acc, test_auc = test(full_model, test_data, device)
                
                # Record metrics
                full_train_losses.append(loss)
                full_test_accs.append(test_acc)
                full_test_aucs.append(test_auc)
                
                # Also record train accuracy if needed (using test data for simplicity)
                train_acc, _ = test(full_model, train_data, device)
                full_train_accs.append(train_acc)

                if test_acc > best_full_acc:
                    best_full_acc = test_acc

                if epoch % 10 == 0:
                    print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f}")

            full_end_time = time.time()
            full_time_per_epoch = (full_end_time - full_start_time) / epochs

            # Subgraph sampling training
            print(f"\n----- Subgraph Sampling Training -----")
            best_sampled_acc = 0
            sampled_start_time = time.time()
            
            # Record training history
            sampled_train_losses = []
            sampled_train_accs = []
            sampled_test_accs = []
            sampled_test_aucs = []

            for epoch in range(1, epochs + 1):
                loss = train_sampled_graph(sampled_model, train_loader, sampled_optimizer, criterion, device)
                test_acc, test_auc = test(sampled_model, test_data, device)
                
                # Record metrics
                sampled_train_losses.append(loss)
                sampled_test_accs.append(test_acc)
                sampled_test_aucs.append(test_auc)
                
                # Also record train accuracy if needed (using test data for simplicity)
                train_acc, _ = test(sampled_model, train_data, device)
                sampled_train_accs.append(train_acc)

                if test_acc > best_sampled_acc:
                    best_sampled_acc = test_acc

                if epoch % 10 == 0:
                    print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f}")

            sampled_end_time = time.time()
            sampled_time_per_epoch = (sampled_end_time - sampled_start_time) / epochs

            # Record results
            results[dataset_name][model_type] = {
                'full_acc': best_full_acc,
                'sampled_acc': best_sampled_acc,
                'full_time': full_time_per_epoch,
                'sampled_time': sampled_time_per_epoch
            }
            
            # Store training history
            training_history[dataset_name][model_type] = {
                'full': {
                    'losses': full_train_losses,
                    'train_accs': full_train_accs,
                    'test_accs': full_test_accs,
                    'test_aucs': full_test_aucs
                },
                'sampled': {
                    'losses': sampled_train_losses,
                    'train_accs': sampled_train_accs,
                    'test_accs': sampled_test_accs,
                    'test_aucs': sampled_test_aucs
                }
            }

            print(f"\n{model_type} final results on {dataset_name}:")
            print(f"Full graph training accuracy: {best_full_acc:.4f}, Time per epoch: {full_time_per_epoch:.4f}s")
            print(f"Subgraph sampling training accuracy: {best_sampled_acc:.4f}, Time per epoch: {sampled_time_per_epoch:.4f}s")
            
            # Plot and save training curves for this model
            plot_training_curves(dataset_name, model_type, training_history[dataset_name][model_type])

    # Visualize results
    visualize_results(results)
    
    # Save training history for further analysis
    return results, training_history

if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(24)
    import numpy as np
    np.random.seed(24)
    
    results = run_experiment()

    # Print final results summary
    print("\n\n===========================================================")
    print("Link Prediction Experiment Results Summary:")
    for dataset_name, models_data in results.items():
        print(f"\nDataset: {dataset_name}")
        print("Model\t\tFull Graph Acc\tSubgraph Acc\tFull Time\tSubgraph Time")
        for model_type, metrics in models_data.items():
            print(
                f"{model_type}\t\t{metrics['full_acc']:.4f}\t\t{metrics['sampled_acc']:.4f}\t\t{metrics['full_time']:.4f}s\t\t{metrics['sampled_time']:.4f}s")
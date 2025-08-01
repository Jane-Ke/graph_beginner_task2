# read_data.py
# 2025-08-01
# 从data目录下读取数据

# read_data.py
import os
import torch
from torch_geometric.datasets import Planetoid, Flickr
from torch_geometric.transforms import NormalizeFeatures, RandomLinkSplit
from torch_geometric.utils import negative_sampling

def load_dataset(dataset_name, local_root_base="data"):
    """
    Load and preprocess dataset for link prediction task.
    
    Args:
        dataset_name (str): Name of the dataset (Cora, Citeseer, Flickr)
        local_root_base (str): Base path for local datasets
        
    Returns:
        tuple: (dataset, train_data, val_data, test_data)
    """
    local_root = f"{local_root_base}/{dataset_name}/{dataset_name}"

    if dataset_name in ['Cora', 'Citeseer']:
        # Check if local dataset exists
        if os.path.exists(local_root):
            print(f"Using local dataset: {local_root}")
            dataset = Planetoid(
                root=f"{local_root_base}/{dataset_name}",
                name=dataset_name,
                transform=NormalizeFeatures()
            )
        else:
            print(f"Local dataset not found, downloading to default path")
            dataset = Planetoid(
                root=f"data/{dataset_name}",
                name=dataset_name,
                transform=NormalizeFeatures()
            )

        data = dataset[0]

    elif dataset_name == 'Flickr':
        dataset = Flickr(
            root='data/Flickr',
            transform=NormalizeFeatures()
        )
        data = dataset[0]
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # Data splitting configuration
    transform = RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        is_undirected=True,
        add_negative_train_samples=False,
        split_labels=True,
        neg_sampling_ratio=1.0
    )

    train_data, val_data, test_data = transform(data)

    # Ensure train data has edge_label_index attribute
    if not hasattr(train_data, 'edge_label_index'):
        train_data.edge_label_index = train_data.edge_index

    # Ensure test data has required attributes
    if not hasattr(test_data, 'edge_label') or not hasattr(test_data, 'edge_label_index'):
        test_pos_edge_index = test_data.edge_index
        test_neg_edge_index = negative_sampling(
            edge_index=test_data.edge_index,
            num_nodes=test_data.num_nodes,
            num_neg_samples=test_pos_edge_index.size(1)
        )
        test_data.edge_label_index = torch.cat([test_pos_edge_index, test_neg_edge_index], dim=1)
        test_data.edge_label = torch.cat([
            torch.ones(test_pos_edge_index.size(1)),
            torch.zeros(test_neg_edge_index.size(1))
        ])

    return dataset, train_data, val_data, test_data
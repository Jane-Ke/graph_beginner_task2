# utils.py
# 2025-08-01
# Visualization utilities for training results
import os
import matplotlib.pyplot as plt
import numpy as np

def visualize_results(results, save_dir='pic'):
    """
    Visualize experiment results.
    
    Args:
        results (dict): Experiment results
        save_dir (str): Directory to save results
    """
    # Configure matplotlib to properly display Chinese characters
    configure_matplotlib_fonts()
    
    os.makedirs(save_dir, exist_ok=True)

    datasets = list(results.keys())
    models = list(results[datasets[0]].keys())

    for dataset_name in datasets:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Dataset {dataset_name} Link Prediction Results Comparison', fontsize=16)
        x = np.arange(len(models))
        width = 0.35

        # Accuracy comparison chart
        full_accs = [results[dataset_name][m]['full_acc'] for m in models]
        sampled_accs = [results[dataset_name][m]['sampled_acc'] for m in models]
        ax1.bar(x - width / 2, full_accs, width, label='Full Graph Training')
        ax1.bar(x + width / 2, sampled_accs, width, label='Subgraph Training')
        ax1.set_title('Test Accuracy Comparison', fontsize=14)
        ax1.set_xticks(x)
        ax1.set_xticklabels(models, rotation=30)
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0.4, 1.0)
        ax1.legend()

        for i, v in enumerate(full_accs):
            ax1.text(i - width / 2, v + 0.01, f'{v:.4f}', ha='center')
        for i, v in enumerate(sampled_accs):
            ax1.text(i + width / 2, v + 0.01, f'{v:.4f}', ha='center')

        # Time comparison chart
        full_times = [results[dataset_name][m]['full_time'] for m in models]
        sampled_times = [results[dataset_name][m]['sampled_time'] for m in models]
        ax2.bar(x - width / 2, full_times, width, label='Full Graph Training')
        ax2.bar(x + width / 2, sampled_times, width, label='Subgraph Training')
        ax2.set_title('Average Training Time Per Epoch (seconds)', fontsize=14)
        ax2.set_xticks(x)
        ax2.set_xticklabels(models, rotation=30)
        ax2.set_ylabel('Time (seconds)')
        ax2.legend()

        for i, v in enumerate(full_times):
            ax2.text(i - width / 2, v + 0.01, f'{v:.4f}', ha='center')
        for i, v in enumerate(sampled_times):
            ax2.text(i + width / 2, v + 0.01, f'{v:.4f}', ha='center')

        plt.tight_layout()
        save_path = f'{save_dir}/{dataset_name}_comparison.png'
        plt.savefig(save_path, dpi=300)
        print(f"\nDataset {dataset_name} link prediction results saved to {save_path}")
        plt.close()

def plot_training_curves(dataset_name, model_type, history):
    """
    Plot training curves for a specific model and dataset.
    
    Args:
        dataset_name (str): Name of the dataset
        model_type (str): Type of the model
        history (dict): Training history containing losses and accuracies
    """
    # Configure matplotlib to properly display Chinese characters
    configure_matplotlib_fonts()
    
    os.makedirs('pic', exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Training Curves for {model_type} on {dataset_name}', fontsize=16)
    
    # Plot loss curves
    axes[0, 0].plot(history['full']['losses'], label='Full Graph Training', color='blue')
    axes[0, 0].plot(history['sampled']['losses'], label='Subgraph Training', color='orange')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot training accuracy curves
    axes[0, 1].plot(history['full']['train_accs'], label='Full Graph Training', color='blue')
    axes[0, 1].plot(history['sampled']['train_accs'], label='Subgraph Training', color='orange')
    axes[0, 1].set_title('Training Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot test accuracy curves
    axes[1, 0].plot(history['full']['test_accs'], label='Full Graph Training', color='blue')
    axes[1, 0].plot(history['sampled']['test_accs'], label='Subgraph Training', color='orange')
    axes[1, 0].set_title('Test Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Plot test AUC curves
    axes[1, 1].plot(history['full']['test_aucs'], label='Full Graph Training', color='blue')
    axes[1, 1].plot(history['sampled']['test_aucs'], label='Subgraph Training', color='orange')
    axes[1, 1].set_title('Test AUC')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('AUC')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    save_path = f'pic/{dataset_name}_{model_type}_training_curves.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves for {model_type} on {dataset_name} saved to {save_path}")

def configure_matplotlib_fonts():
    """
    Configure matplotlib fonts to properly display Chinese characters.
    This function will try multiple font options and use the first available one.
    """
    import matplotlib
    from matplotlib import font_manager
    
    # List of Chinese fonts to try (in order of preference)
    chinese_fonts = [
        'SimHei',                    # Simplified Chinese
        'Microsoft YaHei',           # Microsoft Chinese
        'STHeiti',                   # Songti SC
        'Songti SC',                 # Songti SC
        'Heiti SC',                  # Heiti SC
        'WenQuanYi Micro Hei',       # WenQuanYi
        'Noto Sans CJK SC',          # Noto Sans CJK
        'FangSong',                  # FangSong
        'KaiTi',                     # KaiTi
        'Arial Unicode MS',          # Unicode font
        'DejaVu Sans'                # Fallback font
    ]
    
    # Find available fonts
    available_fonts = set(f.name for f in font_manager.fontManager.ttflist)
    
    # Try to find a suitable Chinese font
    selected_font = None
    for font in chinese_fonts:
        if font in available_fonts:
            selected_font = font
            break
    
    # If no Chinese font is found, use the system default
    if selected_font is None:
        print("Warning: No suitable Chinese font found. Using system default font.")
        return
    
    # Configure matplotlib to use the selected font
    matplotlib.rcParams['font.sans-serif'] = [selected_font, 'DejaVu Sans', 'Arial']
    matplotlib.rcParams['axes.unicode_minus'] = False
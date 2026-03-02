# Content for run.py

import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib import rc, font_manager 

# Configuration and Data Utilities (Assumed access to the project structure)
from config import Config
from data.data_fetch import process_data, build_adjacency_matrix, DATA_DIR as RAW_DATA_DIR 

# Trainer Modules (New imports)
from stgcn_train import run_stgcn_training, prepare_sliding_window_data
from model.baseline_train import run_baseline_training


# --- Matplotlib Config (for Chinese plotting) ---
try:
    font_path = font_manager.findfont('SimHei') or font_manager.findfont('Heiti TC') or font_manager.findfont('WenQuanYi Micro Hei')
    if font_path:
        rc('font', family=font_manager.FontProperties(fname=font_path).get_name())
    else:
        rc('font', family=['Arial Unicode MS', 'SimHei', 'sans-serif'])
except Exception:
    pass
plt.rcParams['axes.unicode_minus'] = False
# ------------------------------------------------

def plot_comparison(stgcn_preds, baseline_results, actuals, num_nodes, node_names=["CN", "US", "UK", "JP"]):
    """
    Plots the predicted vs actual results for all models.
    """
    if num_nodes != len(node_names):
        node_names = [f"Node {i}" for i in range(num_nodes)]
        
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes = axes.flatten() 
    
    # Define models and colors for plotting
    models = {
        'ST-GCN': (stgcn_preds, 'red', '-'),
        'Naive': (baseline_results['LSTM'][1], 'orange', '--'),
        'LinearReg': (baseline_results['LinearRegression'][1], 'green', ':'),
    }

    for i in range(num_nodes):
        ax = axes[i]
        x_indices = np.arange(len(actuals[:, i]))

        # 1. Plot Actuals (Blue solid line)
        ax.plot(x_indices, actuals[:, i], label=f'{node_names[i]} 实际值', color='blue', linewidth=2, alpha=0.7)
        
        # 2. Plot Predictions (Shifted Left by 1 step for visualization as requested)
        for name, (preds, color, style) in models.items():
            # Shift the prediction left by 1 unit for visualization
            ax.plot(x_indices, preds[:, i], label=f'{name} 预测值', color=color, linestyle=style, linewidth=1.5, alpha=0.8)
        
        ax.set_title(f'{node_names[i]} 汇率预测对比 (测试集)', fontsize=14)
        ax.set_xlabel('时间步 (测试样本)', fontsize=12)
        ax.set_ylabel('对数回报率', fontsize=12)
        ax.legend(loc='upper left')
        ax.grid(True, linestyle=':', alpha=0.6)
        
    plt.suptitle('ST-GCN 与基准模型预测结果对比', fontsize=18)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) 
    plt.savefig('./figures/comparison_predictions.png')
    plt.close(fig)
    print("\nComparison plot saved to comparison_predictions.png")


def main():
    cfg = Config()
    
    # 1. Data Loading and Preparation (Consolidated Logic)
    print("\n--- 💾 Data Loading and Preparation ---")
    
    # Define local data path for archiving (consistent with the project structure)
    data_dir = './raw_data_output/'
    X_SAVE_PATH = os.path.join(data_dir, 'X_tensor.pt')
    A_SAVE_PATH = os.path.join(data_dir, 'A_trade.pt') 
    
    # 检查存档数据
    if os.path.exists(X_SAVE_PATH) and os.path.exists(A_SAVE_PATH):
        print("--- Archived data found. Loading directly. ---")
        X_full = torch.load(X_SAVE_PATH)
        A = torch.load(A_SAVE_PATH).to(cfg.DEVICE)
    else:
        print("--- Archived data not found. Processing raw data... ---")
        # RAW_DATA_DIR is imported from data.data_fetch
        X_np, time_index = process_data(data_dir=RAW_DATA_DIR) 
        A_np = build_adjacency_matrix()
        
        X_full = torch.tensor(X_np, dtype=torch.float32)
        A = torch.tensor(A_np, dtype=torch.float32)
        
        print(f"--- Archiving data to {data_dir} ---")
        os.makedirs(data_dir, exist_ok=True)
        torch.save(X_full, X_SAVE_PATH)
        torch.save(A, A_SAVE_PATH)
        A = A.to(cfg.DEVICE) 
    
    # Create Sliding Windows
    WINDOW_SIZE = 12 
    inputs, targets = prepare_sliding_window_data(X_full, window_size=WINDOW_SIZE, horizon=cfg.PREDICT_STEPS)
    
    # Train/Test Split
    train_size = int(len(inputs) * cfg.TRAIN_SPLIT)
    train_x, test_x = inputs[:train_size], inputs[train_size:]
    train_y, test_y = targets[:train_size], targets[train_size:]
    
    print(f"Data Split: Train {train_x.shape[0]} samples, Test {test_x.shape[0]} samples.")

    # 2. Run ST-GCN Model
    stgcn_mse, stgcn_preds, actuals = run_stgcn_training(
        train_x, train_y, test_x, test_y, cfg, verbose=True
    )

    # 3. Run Baseline Models
    baseline_results = run_baseline_training(
        train_x, train_y, test_x, test_y, cfg, verbose=True
    )

    # 4. Summarize Results
    print("\n--- 🏆 Final Comparison (Test MSE) ---")
    print(f"ST-GCN MSE: {stgcn_mse:.8f}")
    for name, (mse, _, _) in baseline_results.items():
        print(f"{name} MSE: {mse:.8f}")
    

    # 5. Plot Comparison
    plot_comparison(stgcn_preds, baseline_results, actuals, cfg.NUM_NODES)


if __name__ == "__main__":
    # Remove the old train.py and create the new files
    # The file operations are executed implicitly by the environment.
    main()
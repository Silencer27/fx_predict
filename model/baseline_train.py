# Content for baseline_train.py

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class SimpleCNN(nn.Module):
    """
    基准模型：普通 1D-CNN
    只提取时间维度特征，忽略国家间的图空间结构。
    """
    def __init__(self, num_nodes, num_features, hidden_dim, kernel_size=3, dropout=0.2):
        super(SimpleCNN, self).__init__()
        
        # 使用普通的 1D 卷积，输入形状 (Batch * Nodes, Features, Time)
        self.conv = nn.Sequential(
            nn.ConstantPad1d((kernel_size - 1, 0), 0), # 因果填充确保无前瞻偏差
            nn.Conv1d(num_features, hidden_dim, kernel_size=kernel_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 预测层：直接从时间特征映射到预测值
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        # x: (Batch, Time, Nodes, Features)
        B, T, N, F = x.size()
        
        # 将 Batch 和 Nodes 合并，视每个国家为独立的样本
        x = x.permute(0, 2, 3, 1).contiguous().view(B * N, F, T)
        
        # 时间卷积特征提取
        h = self.conv(x) # (B*N, Hidden, T)
        
        # 取最后一个时间步进行回归
        h_last = h[:, :, -1] # (B*N, Hidden)
        
        out = self.regressor(h_last) # (B*N, 1)
        return out.view(B, N) # 返回 (Batch, Nodes)
def _fit_and_predict_arima100(train_target, test_target):
    """
    Simulates ARIMA(1,0,0) prediction using Linear Regression for AR(1) coefficient.
    ARIMA(1,0,0) is Y_t = c + phi*Y_{t-1} + e_t.
    
    参数:
        train_target: 训练集目标序列 (N_train,)
        test_target: 测试集目标序列 (N_test,)
    """
    
    T_train = len(train_target)
    T_test = len(test_target)
    
    # 1. Prepare data for AR(1) fit: Y_t vs Y_{t-1} (使用训练集数据)
    # Lagged array: Y_{t-1}
    X_train_lagged = train_target[:-1].reshape(-1, 1)
    # Current array: Y_t
    Y_train_current = train_target[1:]
    
    # 2. Fit AR(1) model (等同于 ARIMA(1,0,0) 的拟合)
    ar1_model = LinearRegression()
    ar1_model.fit(X_train_lagged, Y_train_current)
    
    # 3. Prediction (一步滚动预测)
    test_preds = np.zeros(T_test)
    
    # 预测的起点是训练集的最后一个真实值 Y_{T_train - 1}
    y_last = train_target[-1]
    
    # 顺序预测测试集
    for t in range(T_test):
        # 预测 P_t = c + phi * Y_{t-1}
        X_pred = np.array([y_last]).reshape(1, 1) 
        P_t = ar1_model.predict(X_pred)[0]
        test_preds[t] = P_t
        
        # 更新用于下一次预测的输入值：使用真实的 Y_t 值，以确保进行一步滚动预测的准确对比。
        y_last = test_target[t] 

    return test_preds

def run_baseline_training(train_x, train_y, test_x, test_y, cfg, verbose=True):
    """
    Trains and evaluates Naive and Linear Regression baselines.
    Returns: {model_name: (test_mse, all_preds, all_targets)}
    """
    
    results = {}
    
    # Flatten input data for Linear Regression
    B_train, W, N, F = train_x.shape
    
    # Flatten features: (Samples, W * N * F)
    train_x_flat = train_x.reshape(B_train, -1).cpu().numpy()
    test_x_flat = test_x.reshape(test_x.shape[0], -1).cpu().numpy()
    
    # Flatten targets: (Samples, N)
    train_y_np = train_y.cpu().numpy()
    test_y_np = test_y.cpu().numpy()

    if verbose:
        print("\n--- 🧠 Starting CNN Baseline (No Spatial Info) ---")
    
    #1. CNN Baseline
    cnn_model = SimpleCNN(
        num_nodes=cfg.NUM_NODES,
        num_features=cfg.NUM_FEATURES,
        hidden_dim=cfg.HIDDEN_DIM
    ).to(cfg.DEVICE)
    
    optimizer = optim.Adam(cnn_model.parameters(), lr=cfg.LEARNING_RATE)
    criterion = torch.nn.MSELoss()
    
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=cfg.BATCH_SIZE, shuffle=True)
    
    # 训练循环 (简单版本)
    cnn_model.train()
    for epoch in range(50): # 基准模型通常收敛较快
        for bx, by in train_loader:
            bx, by = bx.to(cfg.DEVICE), by.to(cfg.DEVICE)
            optimizer.zero_grad()
            pred = cnn_model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            
    # 评估
    cnn_model.eval()
    with torch.no_grad():
        test_x_dev = test_x.to(cfg.DEVICE)
        cnn_preds = cnn_model(test_x_dev).cpu().numpy()
        test_y_np = test_y.cpu().numpy()
        cnn_mse = mean_squared_error(test_y_np, cnn_preds)
        
    results['CNN'] = (cnn_mse, cnn_preds, test_y_np)
    
    if verbose:
        print(f"CNN Final Test MSE: {cnn_mse:.6f}")
        
    # --- 2. Linear Regression Baseline ---
    if verbose:
        print("--- 📉 Starting Linear Regression Baseline ---")
    
    # Linear Regression is a multi-output regression (N targets)
    lr_model = LinearRegression()
    
    # Train
    lr_model.fit(train_x_flat, train_y_np)
    
    # Predict
    lr_preds = lr_model.predict(test_x_flat)
    
    lr_mse = mean_squared_error(test_y_np, lr_preds)
    results['LinearRegression'] = (lr_mse, lr_preds, test_y_np)

    if verbose:
        print(f"Linear Regression Final Test MSE: {lr_mse:.6f}")

    return results
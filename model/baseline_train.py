# Content for baseline_train.py

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class SimpleLSTM(nn.Module):
    """
    基准模型：普通 LSTM
    专门捕捉时间维度的长程依赖，不利用图结构信息。
    """
    def __init__(self, num_nodes, num_features, hidden_dim, num_layers=1, dropout=0.2):
        super(SimpleLSTM, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        
        # LSTM 层
        # 输入形状: (Batch * Nodes, Time, Features)
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 预测层
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        # x: (Batch, Time, Nodes, Features)
        B, T, N, F = x.size()
        
        # 将 Batch 和 Nodes 合并，视每个国家为独立的序列样本
        # 调整为 (Batch * Nodes, Time, Features)
        x = x.transpose(1, 2).reshape(B * N, T, F)
        
        # LSTM 前向传播
        # out: (Batch * Nodes, Time, Hidden)
        out, (hn, cn) = self.lstm(x)
        
        # 仅取出最后一个时间步的隐藏状态进行预测
        last_out = out[:, -1, :] 
        
        # 回归预测
        prediction = self.regressor(last_out) 
        
        # 还原形状为 (Batch, Nodes)
        return prediction.view(B, N)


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
        print("\n--- 🧠 Starting LSTM Baseline (Time-series Only) ---")
    
    # 初始化模型
    lstm_model = SimpleLSTM(
        num_nodes=cfg.NUM_NODES,
        num_features=cfg.NUM_FEATURES,
        hidden_dim=cfg.HIDDEN_DIM
    ).to(cfg.DEVICE)
    
    optimizer = optim.Adam(lstm_model.parameters(), lr=cfg.LEARNING_RATE)
    criterion = torch.nn.MSELoss()
    
    # 构建 DataLoader
    train_loader = DataLoader(
        TensorDataset(train_x, train_y), 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=True
    )
    
    # 简易训练循环
    lstm_model.train()
    for epoch in range(50): # 基准模型训练轮次
        for bx, by in train_loader:
            bx, by = bx.to(cfg.DEVICE), by.to(cfg.DEVICE)
            optimizer.zero_grad()
            pred = lstm_model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            
    # 最终评估
    lstm_model.eval()
    with torch.no_grad():
        test_x_device = test_x.to(cfg.DEVICE)
        lstm_preds = lstm_model(test_x_device).cpu().numpy()
        test_y_np = test_y.cpu().numpy()
        lstm_mse = mean_squared_error(test_y_np, lstm_preds)
        
    results['LSTM'] = (lstm_mse, lstm_preds, test_y_np)
    
    if verbose:
        print(f"LSTM Final Test MSE: {lstm_mse:.6f}")
        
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
# Content for baseline_train.py
import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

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
    Trains and evaluates ARIMA(1,0,0) and Linear Regression baselines.
    Returns: {model_name: (test_mse, all_preds, all_targets)}
    """
    
    results = {}
    
    # Flatten input data for Linear Regression
    B_train, W, N, F = train_x.shape
    
    # Flatten features: (Samples, W * N * F)
    train_x_flat = train_x.reshape(B_train, -1).cpu().numpy()
    test_x_flat = test_x.reshape(test_x.shape[0], -1).cpu().numpy()
    
    # Targets: (Samples, N)
    train_y_np = train_y.cpu().numpy()
    test_y_np = test_y.cpu().numpy()

    # --- 1. ARIMA(1,0,0) Baseline ---
    if verbose:
        print("\n--- 📈 Starting ARIMA(1,0,0) Baseline ---")
    
    arima_preds = np.zeros_like(test_y_np)

    for i in range(cfg.NUM_NODES):
        # 对每个国家的汇率对数回报序列独立应用 ARIMA
        train_target_i = train_y_np[:, i]
        test_target_i = test_y_np[:, i]
        
        # 拟合并预测
        preds_i = _fit_and_predict_arima100(train_target_i, test_target_i)
        arima_preds[:, i] = preds_i
        
    arima_mse = mean_squared_error(test_y_np, arima_preds)
    results['ARIMA(1,0,0)'] = (arima_mse, arima_preds, test_y_np)

    if verbose:
        print(f"ARIMA(1,0,0) Final Test MSE: {arima_mse:.6f}")
        
    # --- 2. Linear Regression Baseline (保持不变) ---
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
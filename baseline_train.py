# Content for baseline_train.py

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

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

    # --- 1. Naive Baseline (Persistence Model: Y_t = Y_{t-1, ExRate}) ---
    if verbose:
        print("\n--- 🕰️ Starting Naive Baseline (Y_t = Y_{t-1}) ---")

    # The prediction is the ExRate Log Return from the LAST time step of the input window.
    # The ExRate Log Return is the last feature (index F-1 or -1)
    naive_preds = test_x[:, -1, :, -1].cpu().numpy()
    
    naive_mse = mean_squared_error(test_y_np, naive_preds)
    results['Naive'] = (naive_mse, naive_preds, test_y_np)

    if verbose:
        print(f"Naive Final Test MSE: {naive_mse:.6f}")
        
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
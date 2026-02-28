import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os
import matplotlib.pyplot as plt

# Import modules
from model.model_base import STGCN_Base
from data.data_fetch import build_adjacency_matrix



def prepare_sliding_window_data(X_tensor, window_size=12, horizon=1):
    """
    Turns Time-Series into Supervised Learning Samples (Sliding Window).
    X_tensor: (Total_Time, Nodes, Features)
    
    Returns:
    inputs: (Samples, Window_Size, Nodes, Features)
    targets: (Samples, Nodes) -> Predicting 'ExRate_LogRet' for next step
    """
    total_time, num_nodes, num_features = X_tensor.shape
    inputs = []
    targets = []
    
    # Target Index: ExRate_LogRet is the last feature in data_fetch.py
    target_idx = -1 
    
    for t in range(total_time - window_size - horizon + 1):
        # Input: t to t+window
        x_window = X_tensor[t : t+window_size, :, :]
        # Target: t+window+horizon-1 (The specific target feature)
        y_target = X_tensor[t+window_size+horizon-1, :, target_idx]
        
        inputs.append(x_window)
        targets.append(y_target)
        
    return torch.stack(inputs), torch.stack(targets)

def run_stgcn_training(train_x, train_y, test_x, test_y, cfg, verbose=True):
    """
    Trains and evaluates the ST-GCN model.
    Returns: test_mse, all_preds, all_targets
    """
    if verbose:
        print("\n--- Starting ST-GCN Training ---")

    # Assuming adj matrix (A) is the same for all splits
    A_np = build_adjacency_matrix()
    A = torch.tensor(A_np, dtype=torch.float32).to(cfg.DEVICE)
    
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=cfg.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=cfg.BATCH_SIZE, shuffle=False)

    model = STGCN_Base(
        num_nodes=cfg.NUM_NODES,
        num_features=cfg.NUM_FEATURES,
        hidden_dim=cfg.HIDDEN_DIM,
        dropout=cfg.DROPOUT
    ).to(cfg.DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    criterion = nn.MSELoss() 

    # Training Loop (simplified logic for brevity)
    best_loss = float('inf')
    
    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(cfg.DEVICE), batch_y.to(cfg.DEVICE)
            optimizer.zero_grad()
            preds = model(batch_x, A)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        # Save logic for the best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            # Note: We save to the configured path
            torch.save(model.state_dict(), cfg.MODEL_SAVE_PATH)
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"ST-GCN Epoch {epoch+1}/{cfg.EPOCHS} | Train Loss: {avg_loss:.6f}")

    # Evaluation
    if os.path.exists(cfg.MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(cfg.MODEL_SAVE_PATH, weights_only=True))
    model.eval()
    
    all_preds = [] 
    all_targets = [] 
    test_loss = 0
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(cfg.DEVICE), batch_y.to(cfg.DEVICE)
            preds = model(batch_x, A)
            test_loss += criterion(preds, batch_y).item()
            
            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())

    test_mse = test_loss / len(test_loader)
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    if verbose:
        print(f"ST-GCN Final Test MSE: {test_mse:.6f}")
        
    return test_mse, all_preds, all_targets

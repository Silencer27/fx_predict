import numpy as np
import pandas as pd

def check_spatial_autocorrelation(returns_df, adj_matrix):
    """
    计算 Moran's I 指数以验证空间自相关性
    returns_df: DataFrame (Time x Nodes), 汇率对数收益率
    adj_matrix: ndarray (Nodes x Nodes), 贸易邻接矩阵
    """
    n = adj_matrix.shape[0]
    expected_i = -1 / (n - 1)
    
    # 定义单步计算函数
    def moran_at_t(x, W):
        x_bar = np.mean(x)
        z = x - x_bar
        s0 = np.sum(W)
        numerator = np.dot(z.T, np.dot(W, z))
        denominator = np.sum(z**2)
        return (n / s0) * (numerator / denominator) if denominator != 0 else 0

    # 对所有时间步计算
    moran_values = returns_df.apply(lambda row: moran_at_t(row.values, adj_matrix), axis=1)
    
    avg_i = moran_values.mean()
    print(f"--- Spatial Autocorrelation Test (Moran's I) ---")
    print(f"Observed Average I: {avg_i:.4f}")
    print(f"Expected I (Random): {expected_i:.4f}")
    
    if avg_i > expected_i:
        print("Result: Positive Spatial Autocorrelation confirmed. GNN is suitable.")
    else:
        print("Result: No significant spatial structure found.")
        
    return moran_values
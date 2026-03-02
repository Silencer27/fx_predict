import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import os

# ==========================================
# 1. 配置参数
# ==========================================
COUNTRIES = ['CN', 'US', 'UK', 'JP']  # 节点列表 (N=4)
START_DATE = '2006-01-01'
END_DATE = '2023-12-31'
FREQ = 'M' # 月度频率
DATA_DIR = 'raw_data_output'

# 特征列表 (根据文档描述)
# 注意：'ExRate_Close' 是原始价格，用于计算 'ExRate_LogRet'
RAW_FEATURES = ['CPI', 'PolicyRate', 'RealGDP', 'Equity_Close', 'ExRate_Close']
FINAL_FEATURES = ['CPI', 'PolicyRate', 'RealGDP', 'Equity_Ret', 'ExRate_LogRet']

# ==========================================
# 2. 模拟数据生成 (实际使用时请替换为读取 Excel/CSV)
# ==========================================
def generate_mock_data():
    """
    生成模拟的原始数据，并注入 UIP 关系。
    实际项目中，请用 pd.read_csv() 或 pd.read_excel() 替换此部分。
    """
    dates = pd.date_range(start=START_DATE, end=END_DATE, freq='M')
    quarterly_dates = pd.date_range(start=START_DATE, end=END_DATE, freq='Q')
    total_time = len(dates)
    
    # 1. 生成所有国家的政策利率 (PolicyRate - 关键特征)
    policy_rates = pd.DataFrame(index=dates)
    
    # US (Node 1) is the base rate
    us_rate = np.linspace(0.01, 0.05, total_time) + np.random.normal(0, 0.002, total_time)
    policy_rates['US'] = us_rate
    
    # Other countries rates: simulate random differences
    for country in ['CN', 'UK', 'JP']:
        rates = us_rate * np.random.uniform(0.8, 1.2) + np.random.normal(0, 0.001, total_time)
        policy_rates[country] = rates
        
    # 2. 计算基于 UIP 的目标汇率对数回报 (Target Log Ret)
    # Target LogRet_t ≈ (r_i,t-1 - r_US,t-1) * Beta + Noise
    
    # Policy Rate Difference (i - US)
    rate_diff = policy_rates.drop(columns=['US']).sub(policy_rates['US'], axis=0)
    
    # 滞后 1 期的差异影响当期汇率变化
    target_log_ret = rate_diff.shift(1).fillna(0) * 0.5 
    
    # 添加小噪声
    for col in target_log_ret.columns:
        target_log_ret[col] += np.random.normal(0, 0.0005, total_time)
    
    # 3. 为每个国家构建数据框架 (注入 PolicyRate 和 ExRate_Close)
    data_dict = {}
    for country in COUNTRIES:
        df = pd.DataFrame(index=dates)
        
        # --- PolicyRate (直接使用生成的序列) ---
        df['PolicyRate'] = policy_rates[country]
        
        # --- ExRate_Close (基于 Target Log Ret 重构价格) ---
        if country == 'US':
            # US ExRate_Close is a random walk (its log ret should be near zero)
            df['ExRate_Close'] = 1.0 + np.cumsum(np.random.normal(0, 0.0001, total_time))
        else:
            # Reconstruct ExRate_Close from Target Log Ret
            initial_price = 7.0 if country == 'CN' else 1.2 # Base price
            
            # E_t = E_{t-1} * exp(Target Log Ret_t)
            # 使用累积求和的指数形式来计算价格序列
            series = initial_price * np.exp(target_log_ret[country].cumsum()).shift(1).fillna(1.0)
            df['ExRate_Close'] = series

        
        # --- 其他特征 (随机模拟不变) ---
        df['CPI'] = np.random.normal(100, 2, total_time) # 模拟CPI
        df['Equity_Close'] = 1000 * np.exp(np.cumsum(np.random.normal(0, 0.02, total_time))) # 模拟股票价格

        # 模拟季度数据 (Real GDP)
        df_q = pd.DataFrame(index=quarterly_dates)
        df_q['RealGDP'] = np.random.uniform(2, 8, len(quarterly_dates)) 
        
        # 将季度数据合并到月度索引中 (此时非季度末的月份会有 NaN)
        df = df.join(df_q)
        
        data_dict[country] = df
        
    return data_dict

# ==========================================
# 3. 数据预处理核心逻辑
# ==========================================
def process_data():
    """
    处理真实数据：从 CSV 文件加载、对齐频率、计算收益率、标准化。
    
    参数:
        raw_data_placeholder: 占位符，忽略。
        data_dir: 存放原始 CSV 文件的目录。
        
    返回:
        X_t: 3D NumPy 数组 (Time_Steps, Nodes, Features)
        final_index: 最终对齐的时间索引
    """
    # 1. 初始化存储结构
    # data_by_feature: 键为特征名，值为包含所有国家数据的 DataFrame
    data_by_feature = {} 
    data_dir=DATA_DIR

    # 2. 从 CSV 文件加载数据并处理频率
    for feature_name in RAW_FEATURES:
        file_path = os.path.join(data_dir, f"{feature_name}_raw.csv")
        
        if not os.path.exists(file_path):
            print(f"警告: 缺少文件 {file_path}，跳过此特征。")
            continue
            
        # 读取数据，并将第一列（时间）设为索引
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index)
        
        # 统一将所有数据对齐到月度频率，取月末值
        df_monthly = df.resample('ME').last() 
        
        # 频率特殊处理: RealGDP
        if feature_name == 'RealGDP':
            for country in COUNTRIES:
                if country not in df_monthly.columns: continue
                
                series = df_monthly[country].dropna()
                
                # US RealGDP: 季度数据 (由上一步 resample('M').last() 处理，留下了 NaN)
                if country == 'US':
                    # Quarter-end data (Q) to Monthly (M) ffill
                    # 直接对已月度索引的序列进行 ffill (重复 within months)
                    df_monthly[country] = series.ffill() 
                else:
                    # CN, UK, JP RealGDP: 年度数据 (Annual, A)
                    # 重新对年度数据进行对齐和 ffill (确保年内重复)
                    # 步骤: 1. 确保数据点在年末 (resample('A').last()) 2. Ffill 到月度
                    series_annual = series.resample('YE').last().resample('ME').ffill()
                    df_monthly[country] = series_annual

        # 确保 RealGDP 开头可能出现的 NaNs 被后向填充处理
        if feature_name == 'RealGDP':
            df_monthly = df_monthly.ffill().bfill()
        
        data_by_feature[feature_name] = df_monthly

    # 3. 数据计算和清理 (转换为按国家键控的字典，便于计算收益率)
    country_dfs = {country: pd.DataFrame(index=df_monthly.index) for country in COUNTRIES}
    
    for feature_name, df_feature in data_by_feature.items():
        for country in COUNTRIES:
            if country in df_feature.columns:
                country_dfs[country][feature_name] = df_feature[country]
    
    # 3.1. 计算金融特征 (收益率)
    for country in COUNTRIES:
        df = country_dfs[country]
        if 'Equity_Close' in df.columns:
            # 股票收益率 (月度百分比变化)
            df['Equity_Ret'] = df['Equity_Close'].pct_change()
        if 'ExRate_Close' in df.columns:
            # 汇率对数收益率 (目标)
            df['ExRate_LogRet'] = np.log(df['ExRate_Close'] / df['ExRate_Close'].shift(1))
            
        # 仅保留最终特征
        country_dfs[country] = df[FINAL_FEATURES]

    # 4. 找到最终公共时间索引 (取所有国家数据非NaN行的交集)
    final_index = country_dfs[COUNTRIES[0]].dropna(how='any').index
    for country in COUNTRIES[1:]:
        final_index = final_index.intersection(country_dfs[country].dropna(how='any').index)

    # 5. 标准化 (Z-Score)
    # 我们首先收集所有国家的数据以计算全局的均值和标准差
    all_countries_df = pd.DataFrame()
    for country in COUNTRIES:
        df_clean = country_dfs[country].loc[final_index].copy()
        df_clean['Country'] = country
        all_countries_df = pd.concat([all_countries_df, df_clean])
        country_dfs[country] = df_clean.drop(columns=['Country'])

    # --- 核心修改：定义需要标准化的特征列表，排除 'PolicyRate' ---
    # 理由：保留利率的原始物理含义（百分比/小数），以适配 UIP 理论约束
    features_to_scale = [feat for feat in FINAL_FEATURES if feat != 'PolicyRate']
    
    scalers = {feat: StandardScaler() for feat in features_to_scale}
    
    for feat in FINAL_FEATURES:
        if feat in features_to_scale:
            # 执行标准化
            scalers[feat].fit(all_countries_df[[feat]])
            for country in COUNTRIES:
                country_dfs[country][feat] = scalers[feat].transform(country_dfs[country][[feat]])
        else:
            # 保持原样 (针对 PolicyRate)
            print(f"Skipping normalization for: {feat}")
            for country in COUNTRIES:
                # 确保数据仍然只包含公共索引部分
                country_dfs[country][feat] = country_dfs[country][feat]

    # 6. 构建节点特征矩阵 X_t
    X_list = []
    
    for t in final_index:
        node_features_at_t = []
        for country in COUNTRIES:
            # 获取该国家在 t 时刻的特征向量
            vals = country_dfs[country].loc[t, FINAL_FEATURES].values
            node_features_at_t.append(vals)
        X_list.append(node_features_at_t)
    
    X_t = np.array(X_list, dtype=np.float32)
    
    return X_t, final_index
# ==========================================
# 4. 构建静态邻接矩阵 (Fixed Trade Graph)
# ==========================================
def build_adjacency_matrix():
    """
    构建基于贸易权重的静态邻接矩阵 A_trade。
    形状: (N, N) = (4, 4)
    """
    # 这里使用硬编码的示例权重。
    # 实际操作中：下载 IMF DOTS 数据 -> 计算双边贸易额 -> 归一化
    # 顺序对应: CN, US, UK, JP
    # 横向指进口，纵向指出口
    
    # 假设矩阵 A_ij 表示 j 对 i 的影响 (或 i 与 j 的连接强度)
    # 行归一化通常用于 GCN
    
    weights_state = np.array([
        # CN,  US,   UK,   JP  (列)
        [0.0,  5, 0.7, 7.2], # CN (行)
        [15.7, 0.0,  2.3, 7], # US
        [2.2, 2.4, 0.0,  0.7], # UK
        [6.2, 3.3, 0.3, 0.0 ]  # JP
    ])
    
    raw_weights=weights_state.copy()
    # 添加自环 (Self-loop)，即国家受自身历史影响，通常设为 1
    np.fill_diagonal(raw_weights, 1.0)
    
    # 行归一化 (Row Normalization): 使得每一行的和为 1
    # D^{-1} A
    row_sums = raw_weights.sum(axis=1)
    adj_matrix = raw_weights / row_sums[:, np.newaxis]
    
    return adj_matrix

# ==========================================
# 5. 主执行流程
# ==========================================
if __name__ == "__main__":
    print("1. 正在生成模拟数据...")
    raw_data = generate_mock_data()
    print(f"   - 获取了 {len(raw_data)} 个国家的数据")
    print(f"   - 原始特征示例: {raw_data['CN'].columns.tolist()}")

    print("\n2. 正在处理数据 (对齐、差分、标准化)...")
    X_tensor_np, time_index = process_data()
    
    print("\n3. 正在构建静态贸易图...")
    A_matrix_np = build_adjacency_matrix()

    print("\n4. 转换为 PyTorch 张量 (准备输入模型)...")
    # 转换为 PyTorch Tensor
    X = torch.tensor(X_tensor_np) # 特征矩阵
    A = torch.tensor(A_matrix_np, dtype=torch.float32) # 邻接矩阵

    # ==========================================
    # 输出最终数据维度检查
    # ==========================================
    # 保存数据到文件，A与X
    torch.save(A, "./raw_data_output/A_trade.pt")
    torch.save(X, "./raw_data_output/X_tensor.pt")
    print("-" * 30)
    print("数据准备完成 (Data Ready for ST-GCN-Base)")
    print("-" * 30)
    print(f"时间步数量 (T): {X.shape[0]} (从 {time_index[0].date()} 到 {time_index[-1].date()})")
    print(f"节点数量 (N):   {X.shape[1]} (CN, US, UK, JP)")
    print(f"特征数量 (F):   {X.shape[2]} {FINAL_FEATURES}")
    print(f"特征矩阵 X 形状: {X.shape} -> (Batch/Time, Nodes, Features)")
    print(f"邻接矩阵 A 形状: {A.shape} -> (Nodes, Nodes)")
    print("-" * 30)
    
    print("\n邻接矩阵内容示例 (A_trade):")
    print(np.round(A.numpy(), 2))
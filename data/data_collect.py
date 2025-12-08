import pandas as pd
from pandas_datareader import data as web
import numpy as np
import iFinDPy as dp
import yfinance as yf
import os
proxy ='http://10.46.190.123:7898'
os.environ['HTTP PROXY']= proxy
os.environ['HTTPS PROXY']= proxy

# ==========================================
# 1. 配置参数 (与 data_fetch.py 保持一致)
# ==========================================
COUNTRIES = ['CN', 'US', 'UK', 'JP'] #
RAW_FEATURES = ['CPI', 'PolicyRate', 'RealGDP', 'Equity_Close', 'ExRate_Close'] #, 'BondYield_10Y'
START_DATE = '2006-01-01' #
END_DATE = '2023-12-31' #
DATA_SOURCE_ID = 'FRED' # 默认使用 FRED
SAVE_DIR = 'raw_data_output'

# ------------------------------------------
# 2. FRED/Yahoo 数据 ID 映射表
# ------------------------------------------
# 注意: 某些 FRED ID 可能需要根据实际数据可用性进行微调
ID_MAP = {
    # Macro (FRED)
    ('CPI', 'CN'):    ('CPALTT01CNM659N', 'FRED'), # Quarterly proxy, adjust frequency in process_data
    ('CPI', 'US'):    ('CPIAUCSL', 'FRED'),
    ('CPI', 'UK'):    ('CPALTT01GBM659N', 'FRED'),
    ('CPI', 'JP'):    ('CPALTT01JPM659N', 'FRED'),
    
    ('PolicyRate', 'CN'): ('INTDSRCNM193N', 'FRED'),
    ('PolicyRate', 'US'): ('FEDFUNDS', 'FRED'),
    ('PolicyRate', 'UK'): ('IRLTLT01GBM156N', 'FRED'),
    ('PolicyRate', 'JP'): ('IRLTLT01JPM156N', 'FRED'),

    ('RealGDP', 'CN'):    ('RGDPNACNA666NRUG', 'FRED'), # Quarterly
    ('RealGDP', 'US'):    ('GDPC1', 'FRED'), # Quarterly
    ('RealGDP', 'UK'):    ('RGDPNAGBA666NRUG', 'FRED'), # Quarterly
    ('RealGDP', 'JP'):    ('RGDPNAJPA666NRUG', 'FRED'), # Quarterly
    
    # Financial (Yahoo/FRED)
    # FRED 汇率 ID 使用 DEX 系列 (日度，通常为平均价)
    ('ExRate_Close', 'CN'):  ('DEXCHUS', 'FRED'), # US Dollar to Chinese Yuan (USD/CNY)
    ('ExRate_Close', 'US'):  ('TWEXAFEGSMTH', 'FRED'), # Placeholder for US
    ('ExRate_Close', 'UK'):  ('DEXUSUK', 'FRED'), # US Dollar to UK Pound (USD/GBP)
    ('ExRate_Close', 'JP'):  ('DEXJPUS', 'FRED'), # US Dollar to Japanese Yen (USD/JPY)
    
    # --- 替代方案：将 Equity Close 切换到 FRED 的宏观指数 (如果需要月度数据) ---
    # 注意：FRED 的股票指数可能与 Yahoo 的收盘价存在差异，但更适合宏观分析。
    ('Equity_Close', 'CN'):  ('SPASTT01CNM661N', 'FRED'), # MSCI China Index (Monthly)
    ('Equity_Close', 'US'):  ('SPASTT01USM661N', 'FRED'),          # S&P 500 Index (Daily, need resampling)
    ('Equity_Close', 'UK'):  ('SPASTT01GBM661N', 'FRED'),   # MSCI UK Index (Monthly)
    ('Equity_Close', 'JP'):  ('SPASTT01JPM661N', 'FRED'), # MSCI Japan Index (Monthly)
}


def collect_raw_data():
    """
    使用 pandas_datareader 收集所有宏观和金融特征数据，并合并成
    一个以国家为键的 DataFrame 字典。
    """
    print(f"--- 🚀 正在从 FRED/Yahoo Finance 收集 {len(RAW_FEATURES) * len(COUNTRIES)} 个时间序列数据... ---")
    data_by_country = {country: pd.DataFrame(index=pd.date_range(start=START_DATE, end=END_DATE, freq='ME')) for country in COUNTRIES}
    
    for feature_name in RAW_FEATURES:
        for country in COUNTRIES:
            key = (feature_name, country)
            
            if key not in ID_MAP:
                print(f"Skipping: No ID found for {feature_name} in {country}")
                continue
                
            series_id, source = ID_MAP[key]
            
            try:
                data = web.DataReader(series_id, 'fred', START_DATE, END_DATE)
                
                # FRED 数据通常是 Daily 或 Monthly，需要统一处理为 Monthly 且取月末值 (resample)
                # 季度/月度数据会留下 NaN，这将在 process_data 中通过 ffill/bfill 处理
                data_series = data[data.columns[0]] 
                
                # 统一为月度数据并取月末值 (如果数据是日度的)
                if data_series.index.freqstr is None or data_series.index.freqstr not in ('M'):
                    # 对于日度数据（如 DEX, SP500），降采样到月末收盘价
                    data_monthly = data_series.resample('ME').last().to_frame(name=feature_name)
                else:
                    # 对于已是月度或季度的数据（如 CPI, GDP），仅重新索引
                    data_monthly = data_series.resample('ME').asfreq().to_frame(name=feature_name)
                
                # 合并到对应国家的 DataFrame 中
                # 合并到对应国家的 DataFrame 中
                if country in data_by_country:
                    # 使用 join 合并，保留所有日期
                    data_by_country[country] = data_by_country[country].join(data_monthly, how='left')

            except Exception as e:
                print(f"❌ Error fetching {feature_name} for {country} from {source}: {e}")
                
    # =======================================================
    # 4. NEW: 转换输出格式: 按国家键控 -> 按特征键控
    # =======================================================
    feature_data_dict = {}

    # 获取所有国家 DataFrame 的联合索引 (以确保时间步对齐)
    all_indices = [df.index for df in data_by_country.values()]
    if not all_indices:
        return {}
    
    # 找到最长的、作为基准的索引 (通常是第一个国家的月度索引)
    common_index = data_by_country[COUNTRIES[0]].index 

    for feature_name in RAW_FEATURES:
        feature_df = pd.DataFrame(index=common_index)
        
        for country in COUNTRIES:
            if feature_name in data_by_country[country].columns:
                # 提取该国家的特定特征序列
                series = data_by_country[country][feature_name]
                
                # 确保序列索引与 common_index 对齐
                series = series.reindex(common_index)
                
                # 将序列重命名为国家代码，并加入到特征 DataFrame 中
                feature_df[country] = series
            
        feature_data_dict[feature_name] = feature_df

    return feature_data_dict

def save_raw_data(data_dict, save_dir):
    """
    将按指标键控的数据字典保存为独立的 CSV 文件。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print(f"创建目录: {save_dir}")

    saved_files = []
    print("\n--- 💾 正在保存原始数据 (按指标分开) ---")
    
    for feature_name, df in data_dict.items():
        file_name = f"{feature_name}_raw.csv"
        file_path = os.path.join(save_dir, file_name)
        
        # 排除包含全部 NaN 的特征 (如果某个特征在所有国家都获取失败)
        if df.dropna(how='all').empty:
            print(f"跳过保存 {feature_name}：数据为空或全部为 NaN。")
            continue
            
        df.to_csv(file_path, index=True) # index=True 保存时间索引
        saved_files.append(file_path)
        print(f"已保存: {file_path}")
        
    return saved_files

if __name__ == '__main__':
    # 示例运行
    # 注意: 首次运行需要安装 pandas_datareader, openpyxl, scikit-learn
    # pip install pandas_datareader openpyxl scikit-learn
    
    raw_data = collect_raw_data()
    
    
    if raw_data:
        print("\n--- ✅ 数据收集摘要 ---")
        for feature, df in raw_data.items():
            print(f"\n特征: {feature}")
            print(f"  - 形状: {df.shape}")
            print(f"  - 缺失值计数 (按国家):\n{df.isnull().sum()}")
            
        # 调用保存函数
        saved_files = save_raw_data(raw_data, SAVE_DIR)
        
        if saved_files:
            print("\n--- 🎉 所有原始数据已成功保存。 ---")
    else:
        print("\n--- ❌ 数据收集失败，未生成可保存的数据。 ---")
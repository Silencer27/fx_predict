import torch

class Config:
    # Data Parameters
    NUM_NODES = 4        # CN, US, UK, JP
    NUM_FEATURES = 5     # CPI, PolicyRate, RealGDP, Equity_Ret,  ExRate_LogRet
    PREDICT_STEPS = 1    # Predicting t+1
    
    # Model Hyperparameters
    HIDDEN_DIM = 32      # Hidden dimension size
    DROPOUT = 0.2
    KERNEL_SIZE = 3      # Convolution kernel size
    
    # Training Parameters
    BATCH_SIZE = 16
    LEARNING_RATE = 0.001
    EPOCHS = 800
    TRAIN_SPLIT = 0.8
    
    # Hardware
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 模型加载控制 (Model Loading Control)
    # 0: 不加载模型，从头开始训练 (Start from scratch)
    # 1: 加载之前表现最好的模型 (Load best performing model)
    LOAD_BEST_MODEL = 1
    
    # Paths
    MODEL_SAVE_PATH = "./model/stgcn_base_model.pth"
    
    # 理论约束权重 (Economic Constraint Weights)
    LAMBDA_UIP = 0.1     # UIP约束权重 (对应摘要 lambda_1)
    LAMBDA_TRADE = 0.05  # 贸易一致性权重 (对应摘要 lambda_2)
    
    # 特征与节点索引 (需与 data_fetch.py 保持一致)
    # FINAL_FEATURES = ['CPI', 'PolicyRate', 'RealGDP', 'Equity_Ret', 'ExRate_LogRet']
    POLICY_RATE_IDX = 1  # 政策利率在特征维度中的索引
    US_NODE_IDX = 1      # 美国在节点列表 [CN, US, UK, JP] 中的索引
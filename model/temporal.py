import torch
import torch.nn as nn

class CausalConv1d(nn.Module):
    """
    Section 4.1: Temporal Module
    A lightweight temporal extractor: H_t = ReLU(Conv1D(X))
    
    We use causal padding to ensure no information leakage from the future.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, dropout=0.2):
        super(CausalConv1d, self).__init__()
        
        # Padding logic: to keep output length same as input length in causal mode,
        # we pad (kernel_size - 1) zeros to the left.
        self.pad_size = kernel_size - 1
        self.conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=0 # We handle padding manually
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Input x shape: (Batch * Nodes, Features, Time_Steps)
        Output shape:  (Batch * Nodes, Out_Channels, Time_Steps)
        """
        # 1. Causal Padding (Left side only)
        # x is (B, C, T), we pad last dim: (left, right)
        x_padded = torch.nn.functional.pad(x, (self.pad_size, 0))
        
        # 2. Convolution
        out = self.conv1d(x_padded)
        
        # 3. Activation & Dropout
        return self.dropout(self.relu(out))
    

class LSTMTemporal(nn.Module):
    """
    替换方案：使用 LSTM 捕捉长程时间依赖
    接口保持与 CausalConv1d 一致，接收 (Batch*Nodes, Features, Time)
    """
    def __init__(self, in_channels, out_channels, num_layers=1, dropout=0.2):
        super(LSTMTemporal, self).__init__()
        
        # LSTM 处理序列数据，batch_first=True 表示输入为 (Batch, Time, Features)
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=out_channels,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Input x: (Batch * Nodes, Features, Time)
        Output:  (Batch * Nodes, Out_Channels, Time)
        """
        # 1. 转换维度以适应 LSTM: (B*N, F, T) -> (B*N, T, F)
        x = x.transpose(1, 2) 
        
        # 2. LSTM 前向计算
        # out 形状: (Batch * Nodes, Time, Hidden)
        out, (hn, cn) = self.lstm(x)
        
        # 3. 转换回原有维度: (B*N, T, Hidden) -> (B*N, Hidden, T)
        out = out.transpose(1, 2)
        
        return self.dropout(out)
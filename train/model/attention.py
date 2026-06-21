import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch
import torchvision
import math

RNNS = ['LSTM', 'GRU']
class RNNEncoder(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, nlayers=2, dropout=0.2,
                bidirectional=True, rnn_type='LSTM'):
        super(RNNEncoder, self).__init__()
        self.bidirectional = bidirectional
        assert rnn_type in RNNS, 'Use one of the following: {}'.format(str(RNNS))
        rnn_cell = getattr(nn, rnn_type) # fetch constructor from torch.nn, cleaner than if
        self.rnn = rnn_cell(embedding_dim, hidden_dim, nlayers, 
                            dropout=dropout, bidirectional=bidirectional, batch_first=True)
                            
    def forward(self, seq):
        seq = seq.unsqueeze(0)
        out, _ = self.rnn(seq)
        if out.dim() == 3:  # 正常情况: [1, seq_len, hidden_size]
            last_hidden = out[:, -1, :]  # [1, hidden_size]
        else:  # seq_len=1时: [1, hidden_size]
            last_hidden = out  # 已经是最后一个时间步，无需索引
        last_hidden = last_hidden.squeeze(0)
        return last_hidden
    
    def get_all_hidden(self, seq):
        seq = seq.unsqueeze(0)
        out, _ = self.rnn(seq)
        if out.dim() == 3:
            out = out.squeeze(0)
        return out
    
    def get_all(self, seq):
        seq = seq.unsqueeze(0)
        return self.rnn(seq)
    
class FeatureAwareAttention(nn.Module):
    """
    基于特征向量生成注意力权重来增强特征的模块
    
    输入:
        feat1_vector: 特征1向量，形状为[batch_size, feat1_dim]
        feat2_vector: 特征2向量，形状为[batch_size, feat2_dim]
    
    输出:
        enhanced_feature: 增强后的特征2，形状为[batch_size, feat2_dim]
        attention_weights: 生成的注意力权重，形状为[batch_size, feat2_dim]
    """
    def __init__(self, feat1_dim, feat2_dim, hidden_dim=None, activation='sigmoid'):
        """
        初始化注意力模块
        
        参数:
            feat1_dim: 特征1向量的维度
            feat2_dim: 特征2向量的维度
            hidden_dim: 中间层维度，默认为(feat1_dim + feat2_dim) // 2
            activation: 注意力权重的激活函数，可选'sigmoid'或'softmax'
        """
        super().__init__()
        
        # 设置默认隐藏层维度
        if hidden_dim is None:
            hidden_dim = (feat1_dim + feat2_dim) // 2
            
        # 定义将特征1向量映射到特征2维度的网络
        self.attention_network = nn.Sequential(
            nn.Linear(feat1_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, feat2_dim)
        )
        
        # 选择激活函数
        if activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'softmax':
            self.activation = nn.Softmax(dim=1)
        else:
            raise ValueError("激活函数仅支持'sigmoid'或'softmax'")
            
    def forward(self, feat1_vector, feat2_vector):
        """前向传播计算注意力权重并增强特征"""
        # 生成注意力权重
        raw_weights = self.attention_network(feat1_vector)
        attention_weights = self.activation(raw_weights)
        
        # 应用注意力权重增强特征
        enhanced_feature = feat2_vector * attention_weights
        
        return enhanced_feature, attention_weights
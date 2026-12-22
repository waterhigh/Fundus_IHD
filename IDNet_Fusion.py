# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.transforms import Resize

class HealNetFusionLayer(nn.Module):
    """
    HEALNet中的单层融合单元。
    共享的隐向量(S)将依次通过三个交叉注意力块，分别与左眼、右眼和临床特征进行交互。
    """
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()
        # 为每个模态创建一个独立的交叉注意力模块
        self.attn_left = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_right = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_clinical = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        # 仿照HEALNet，在每次注意力操作后加入前馈网络 (Feed-Forward Network)
        self.ffn_left = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))
        self.ffn_right = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))
        self.ffn_clinical = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))
        
        # 使用LayerNorm增加训练稳定性
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.norm4 = nn.LayerNorm(embed_dim)
        self.norm5 = nn.LayerNorm(embed_dim)
        self.norm6 = nn.LayerNorm(embed_dim)


    def forward(self, shared_latent, left_vec, right_vec, clinical_vec):
        # shared_latent: [B, 1, D], left_vec/right_vec/clinical_vec: [B, 1, D]
        
        # 1. 与左眼特征交互
        s_after_left, _ = self.attn_left(query=self.norm1(shared_latent), key=left_vec, value=left_vec)
        s_after_left = shared_latent + s_after_left # 残差连接
        s_after_left = s_after_left + self.ffn_left(self.norm2(s_after_left)) # FFN

        # 2. 与右眼特征交互
        s_after_right, _ = self.attn_right(query=self.norm3(s_after_left), key=right_vec, value=right_vec)
        s_after_right = s_after_left + s_after_right # 残差连接
        s_after_right = s_after_right + self.ffn_right(self.norm4(s_after_right)) # FFN
        
        # 3. 与临床特征交互
        s_after_clinical, _ = self.attn_clinical(query=self.norm5(s_after_right), key=clinical_vec, value=clinical_vec)
        s_after_clinical = s_after_right + s_after_clinical # 残差连接
        s_after_clinical = s_after_clinical + self.ffn_clinical(self.norm6(s_after_clinical)) # FFN
        
        return s_after_clinical


class IDNetFusion(nn.Module):
    """
    完整的HEALNet风格融合器，包含一个可学习的共享隐向量和多层融合单元。
    """
    def __init__(self, embed_dim, num_layers=2, num_heads=8, dropout=0.1):
        super().__init__()
        # 可学习的共享隐向量，作为初始的“诊断报告”
        self.shared_latent = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # 堆叠多个融合层，实现迭代更新
        self.fusion_layers = nn.ModuleList(
            [HealNetFusionLayer(embed_dim, num_heads, dropout) for _ in range(num_layers)]
        )

    def forward(self, left_vec, right_vec, clinical_vec):
        B = left_vec.shape[0]
        # 将共享隐向量扩展到当前批次大小
        s = self.shared_latent.expand(B, -1, -1)
        
        # 为每个模态特征增加一个序列维度以适应注意力模块
        left_vec = left_vec.unsqueeze(1)
        right_vec = right_vec.unsqueeze(1)
        clinical_vec = clinical_vec.unsqueeze(1)
        
        # 依次通过每个融合层进行迭代
        for layer in self.fusion_layers:
            s = layer(s, left_vec, right_vec, clinical_vec)
            
        return s.squeeze(1) # 返回最终融合后的特征向量 [B, D]
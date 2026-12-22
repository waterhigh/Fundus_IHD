#coding=gbk
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.transforms import Resize
from PIL import Image
import numpy as np
import matplotlib.cm as cm

# 假设您的 RETFound 模型定义在 'models_vit.py' 文件中
from models_vit import RETFound_mae 

# 假设您的 IDNetFusion 模块定义在 'IDNet_Fusion.py' 文件中
# 如果不是，请取消下面这行注释，并将您的 IDNetFusion 代码粘贴到这个文件中
# from IDNet_Fusion import IDNetFusion 

# ==============================================================================
# 模块 0: RETFound 模型加载器
# ==============================================================================
def get_retfound_model(pretrained_path: str):
    """加载预训练的RETFound模型作为视觉骨干网络。"""
    print("Initializing RETFound_mae model for feature extraction...")
    image_encoder = RETFound_mae(img_size=224, num_classes=0, global_pool=True)

    print(f"Loading RETFound pretrained weights from '{pretrained_path}'...")
    try:
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        image_encoder.load_state_dict(checkpoint['model'], strict=False)
        print("RETFound weights loaded successfully.")
    except FileNotFoundError:
        raise FileNotFoundError(f"FATAL: RETFound weights file not found at '{pretrained_path}'.")
    except Exception as e:
        raise IOError(f"Error loading RETFound weights: {e}")
    return image_encoder


# ==============================================================================
# 模块 1: 临床特征编码器
# ==============================================================================
class ClinicalFeatureEncoder(nn.Module):
    """处理年龄、性别、吸烟和饮酒史的编码器。"""
    def __init__(self, cat_embed_dim=16, drink_num_classes=3, output_dim=1024, smoke_num_classes=3):
        super().__init__()
        self.gender_embedding = nn.Embedding(num_embeddings=2, embedding_dim=cat_embed_dim)
        self.smoke_embedding = nn.Embedding(num_embeddings=smoke_num_classes, embedding_dim=cat_embed_dim)
        self.drink_embedding = nn.Embedding(num_embeddings=drink_num_classes, embedding_dim=cat_embed_dim)
        
        total_input_dim = 1 + cat_embed_dim * 3
        
        self.mlp = nn.Sequential(
            nn.Linear(total_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, output_dim)
        )
        
    def forward(self, age, gender, smoke, drink):
        gender_feat = self.gender_embedding(gender.long()).squeeze(1)
        drink_feat = self.drink_embedding(drink.long()).squeeze(1)
        smoke_feat = self.smoke_embedding(smoke.long()).squeeze(1)
        
        combined_feat = torch.cat([age, gender_feat, smoke_feat, drink_feat], dim=1)
        clinical_vector = self.mlp(combined_feat)
        return clinical_vector


# ==============================================================================
# 模块 2: 门控注意力多示例学习 (您找到的原始正确版本 + 可解释性)
# ==============================================================================
class AttentionMIL(nn.Module):
    """
    使用Gated Attention机制聚合一个“实例包”，输出为单个聚合后的特征向量。
    """
    def __init__(self, in_features, hidden_features=256, **kwargs):
        super().__init__()
        self.gate_fc1 = nn.Linear(in_features, hidden_features)
        self.gate_fc2 = nn.Linear(in_features, hidden_features)
        self.gate_fc3 = nn.Linear(hidden_features, 1)

    def forward(self, x, return_attention=False):
        # x: [B, num_patches, in_features]
        g_tanh = torch.tanh(self.gate_fc1(x))
        g_sigmoid = torch.sigmoid(self.gate_fc2(x))
        gated_x = g_tanh * g_sigmoid

        attention_weights = self.gate_fc3(gated_x)  # [B, num_patches, 1]
        attention_weights = F.softmax(attention_weights, dim=1)

        # [B, 1, num_patches] @ [B, num_patches, in_features] -> [B, 1, in_features]
        aggregated_vector = torch.bmm(attention_weights.transpose(1, 2), x)
        aggregated_vector = aggregated_vector.squeeze(1) # -> [B, in_features]
        
        if return_attention:
            return aggregated_vector, attention_weights.squeeze(-1)
            
        return aggregated_vector


# ==============================================================================
# 模块 3: 单眼图像编码器 (滑动窗口 + MIL)
# ==============================================================================
class SAMEnhancedEncoder(nn.Module):
    """结合滑动窗口切块和AttentionMIL的单眼图像编码器。"""
    def __init__(self, feature_dim=1024, image_size=(2048, 1536), tile_size=512, overlap=0.5):
        super().__init__()
        self.image_size = image_size
        self.tile_size = tile_size
        self.stride = int(tile_size * (1 - overlap))
        
        img_h, img_w = self.image_size
        self.num_tiles_h = (img_h - tile_size) // self.stride + 1
        self.num_tiles_w = (img_w - tile_size) // self.stride + 1
        self.num_tiles = self.num_tiles_h * self.num_tiles_w
        
        print(f"Sliding Window Config:")
        print(f"  - Image Size: {self.image_size}")
        print(f"  - Tile Size: {self.tile_size}, Stride: {self.stride}")
        print(f"  - Grid: {self.num_tiles_h}(h) x {self.num_tiles_w}(w) = {self.num_tiles} tiles.")

        # 注意：这里的RETFound路径是示例，请根据您的实际路径修改
        self.transformer_backbone = get_retfound_model("/home/eyeuser/link2zhihuieye/RETFound_MAE/RETfound_weights/RETFound_mae_natureCFP.pth") 
        backbone_dim = 1024 # RETFound的输出维度
        self.resize_transform = Resize((224, 224), antialias=True)
        self.projection = nn.Linear(backbone_dim, feature_dim)

        self.pos_embed_h = nn.Parameter(torch.randn(1, self.num_tiles_h, 1, feature_dim))
        self.pos_embed_w = nn.Parameter(torch.randn(1, 1, self.num_tiles_w, feature_dim))

        self.mil_aggregator = AttentionMIL(in_features=feature_dim)

    def forward(self, x, return_attention=False):
        B, C, H, W = x.shape
        patches = F.unfold(x, kernel_size=self.tile_size, stride=self.stride).transpose(1, 2)
        all_tiles = patches.reshape(B * self.num_tiles, C, self.tile_size, self.tile_size)

        resized_tiles = self.resize_transform(all_tiles)
        tile_features = self.transformer_backbone(resized_tiles)

        projected_features = self.projection(tile_features)
        instance_features = projected_features.view(B, self.num_tiles_h, self.num_tiles_w, -1)

        pos_embedding_2d = self.pos_embed_h + self.pos_embed_w
        x_t = instance_features + pos_embedding_2d
        x_t_flat = x_t.view(B, self.num_tiles, -1)
        
        return self.mil_aggregator(x_t_flat, return_attention=return_attention)


# ==============================================================================
# 模块 4: IDNet/HealNet 融合模块 (您提供的版本)
# ==============================================================================
class HealNetFusionLayer(nn.Module):
    """单层融合单元，共享隐向量与各模态特征依次进行交叉注意力交互。"""
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn_left = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_right = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_clinical = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_left = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))
        self.ffn_right = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))
        self.ffn_clinical = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.norm4 = nn.LayerNorm(embed_dim)
        self.norm5 = nn.LayerNorm(embed_dim)
        self.norm6 = nn.LayerNorm(embed_dim)

    def forward(self, shared_latent, left_vec, right_vec, clinical_vec):
        # All three attention blocks read the same three modality tokens.
        memory = torch.cat([left_vec, right_vec, clinical_vec], dim=1)  # [B, 3, D]
        s_after_left, _ = self.attn_left(query=self.norm1(shared_latent), key=memory, value=memory)
        s_after_left = shared_latent + s_after_left
        s_after_left = s_after_left + self.ffn_left(self.norm2(s_after_left))
        s_after_right, _ = self.attn_right(query=self.norm3(s_after_left), key=memory, value=memory)
        s_after_right = s_after_left + s_after_right
        s_after_right = s_after_right + self.ffn_right(self.norm4(s_after_right))
        s_after_clinical, _ = self.attn_clinical(query=self.norm5(s_after_right), key=memory, value=memory)
        s_after_clinical = s_after_right + s_after_clinical
        s_after_clinical = s_after_clinical + self.ffn_clinical(self.norm6(s_after_clinical))
        return s_after_clinical

class IDNetFusion(nn.Module):
    """完整的融合器，内部自动处理2D到3D的维度转换。"""
    def __init__(self, embed_dim, num_layers=2, num_heads=8, dropout=0.1):
        super().__init__()
        self.shared_latent = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.fusion_layers = nn.ModuleList(
            [HealNetFusionLayer(embed_dim, num_heads, dropout) for _ in range(num_layers)]
        )

    def forward(self, left_vec, right_vec, clinical_vec):
        B = left_vec.shape[0]
        s = self.shared_latent.expand(B, -1, -1)
        
        # 模块内部自动处理维度转换
        left_vec_seq = left_vec.unsqueeze(1)
        right_vec_seq = right_vec.unsqueeze(1)
        clinical_vec_seq = clinical_vec.unsqueeze(1)
        
        for layer in self.fusion_layers:
            s = layer(s, left_vec_seq, right_vec_seq, clinical_vec_seq)
            
        return s.squeeze(1)


# ==============================================================================
# 模块 5: 最终的主模型 (最终正确版本)
# ==============================================================================
class MultiModalHealNetModel(nn.Module):
    """
    整合所有模块的最终模型。
    """
    def __init__(self, image_size=(2048, 1536), 
                 tile_size=512, 
                 overlap=0.5, 
                 embed_dim=1024, 
                 num_classes=2, 
                 dropout=0.5,
                 fusion_layers=2,
                 smoke_num_classes=3):
        super().__init__()
        
        self.single_eye_encoder = SAMEnhancedEncoder(
            image_size=image_size,
            tile_size=tile_size,
            overlap=overlap,
            feature_dim=embed_dim
        )
        self.clinical_encoder = ClinicalFeatureEncoder(
            cat_embed_dim=16, 
            drink_num_classes=3,
            smoke_num_classes=smoke_num_classes,
            output_dim=embed_dim
        )
        self.fusion_module = IDNetFusion(
            embed_dim=embed_dim,
            num_layers=fusion_layers
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        self.projection_head_image = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256)
        )

    def forward(self, left_eye_img, right_eye_img, age, sex, drink, smoke):
        """标准的训练/推理前向传播。"""
        left_vector = self.single_eye_encoder(left_eye_img)
        right_vector = self.single_eye_encoder(right_eye_img)
        clinical_vector = self.clinical_encoder(age, sex, smoke, drink)
        
        z_left = self.projection_head_image(left_vector)
        z_right = self.projection_head_image(right_vector)
        
        # 直接将2D向量传入融合模块，由其内部处理维度
        fused_vector = self.fusion_module(left_vector, right_vector, clinical_vector)
        
        logits = self.classifier(fused_vector)
        
        return logits, z_left, z_right

    def forward_with_attention(self, left_eye_img, right_eye_img, age, sex, drink, smoke):
        """专用于可解释性分析，额外返回注意力图。"""
        left_vector, left_attention = self.single_eye_encoder(left_eye_img, return_attention=True)
        right_vector, right_attention = self.single_eye_encoder(right_eye_img, return_attention=True)
        clinical_vector = self.clinical_encoder(age, sex, smoke, drink)

        z_left = self.projection_head_image(left_vector)
        z_right = self.projection_head_image(right_vector)

        fused_vector = self.fusion_module(left_vector, right_vector, clinical_vector)
        
        logits = self.classifier(fused_vector)

        return logits, z_left, z_right, left_attention, right_attention


# ==============================================================================
# 模块 6: 可解释性可视化工具
# ==============================================================================
def generate_and_save_heatmap(original_image_tensor, attention_weights, grid_size, output_path, colormap=cm.jet, alpha=0.5):
    """根据原始图像和注意力权重生成并保存热力图。"""
    # 反归一化 (如果您的数据加载器做了归一化)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_tensor_unnorm = original_image_tensor.cpu() * std + mean
    img_tensor_unnorm = torch.clamp(img_tensor_unnorm, 0, 1)

    img_pil = Image.fromarray((img_tensor_unnorm.numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
    
    num_tiles_h, num_tiles_w = grid_size
    attention_grid = attention_weights.view(num_tiles_h, num_tiles_w).cpu().numpy()
    
    attention_resized = Image.fromarray(attention_grid).resize(img_pil.size, resample=Image.BICUBIC)
    attention_heatmap = np.array(attention_resized)

    heatmap_normalized = (attention_heatmap - np.min(attention_heatmap)) / (np.max(attention_heatmap) - np.min(attention_heatmap))
    heatmap_colored = (colormap(heatmap_normalized)[:, :, :3] * 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_colored)
    
    blended_img = Image.blend(img_pil, heatmap_pil, alpha=alpha)
    
    blended_img.save(output_path)
    print(f"Heatmap saved to '{output_path}'")


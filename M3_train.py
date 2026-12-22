# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from M3_checkpoint import save_clinical_config
import os
import numpy as np
from torch.nn import functional as F

# --- 确认导入的模型和数据集与我们构建的一致 ---
from M3_model_xilidu import MultiModalHealNetModel # <-- 确保这是你最终的模型类名
from M3_datasets import PairedEyeDataset      # <-- 确保这是你最终的数据集类名

# 禁用timm库中的权重加载消息，保持输出整洁
import logging
logging.getLogger('timm').setLevel(logging.ERROR)

# ==============================================================================
# 损失函数定义
# ==============================================================================

class FocalLoss(nn.Module):
    """
    您提供的Focal Loss实现，无需修改。
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 注意：此实现不使用 class_counts。如果需要类平衡版本，需要修改此 forward 函数。
        B, C = inputs.shape
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        alpha_t = torch.full_like(targets, 1 - self.alpha, dtype=torch.float32)
        alpha_t[targets == 1] = self.alpha
        
        focal_loss = alpha_t * (1 - pt)**self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class SupConLoss(nn.Module):
    """
    标准的监督对比损失 (Supervised Contrastive Loss) 实现
    源自: https://github.com/HobbitLong/SupContrast
    """
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        
        anchor_feature = contrast_feature
        anchor_count = contrast_count

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

# ==============================================================================
# 训练与评估函数
# ==============================================================================

def plot_history(history, save_path):
    """
    绘图函数，根据新的history keys进行了微调。
    """
    epochs = range(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 18))
    fig.suptitle('Training History', fontsize=16)
    
    ax1.plot(epochs, history['train_loss'], 'bo-', label='Total Training Loss')
    ax1.plot(epochs, history['train_cls_loss'], 'go--', label='Training Classification Loss')
    ax1.plot(epochs, history['train_con_loss'], 'yo--', label='Training Contrastive Loss')
    ax1.plot(epochs, history['val_loss'], 'ro-', label='Validation Loss')
    ax1.set_title('Loss vs. Epochs'); ax1.legend(); ax1.grid(True)
    
    ax2.plot(epochs, history['train_acc'], 'bo-', label='Training Accuracy')
    ax2.plot(epochs, history['val_acc'], 'ro-', label='Validation Accuracy')
    ax2.set_title('Accuracy vs. Epochs'); ax2.legend(); ax2.grid(True)
    
    ax3.plot(epochs, history['train_auc'], 'bo-', label='Training AUC')
    ax3.plot(epochs, history['val_auc'], 'ro-', label='Validation AUC')
    ax3.set_title('AUC vs. Epochs'); ax3.legend(); ax3.grid(True)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path)
    print(f"训练历史曲线图已保存至: {save_path}")


def train_one_epoch(model, dataloader, criterion_cls, criterion_con, lambda_con, optimizer, device, scaler, accumulation_steps):
    """
    您提供的单轮训练函数，已适配主逻辑。
    - 处理模型的三个输出 (logits, z_left, z_right)。
    - 计算分类损失和影像专属的监督对比损失。
    """
    model.train()
    running_loss, running_cls_loss, running_con_loss = 0.0, 0.0, 0.0
    all_labels, all_preds_proba = [], []

    progress_bar = tqdm(dataloader, desc="Training", unit="batch")
    optimizer.zero_grad(set_to_none=True)

    for i, batch in enumerate(progress_bar):
        # 1. 数据解包
        left_images = batch['left_image'].to(device, non_blocking=True)
        right_images = batch['right_image'].to(device, non_blocking=True)
        ages = batch['age'].to(device, non_blocking=True)
        genders = batch['gender'].to(device, non_blocking=True)
        drinks = batch['drink'].to(device, non_blocking=True)
        smokes = batch['smoke'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        
        with autocast():
            # 2. 模型前向传播，获取三个输出
            logits, z_left, z_right = model(left_images, right_images, ages, genders, drinks, smokes)
            
            # 3. 计算分类损失
            loss_cls = criterion_cls(logits, labels)
            
            # 4. 在纯影像特征上进行对比学习
            z_left_norm = F.normalize(z_left, dim=1)
            z_right_norm = F.normalize(z_right, dim=1)
            contrastive_features = torch.stack([z_left_norm, z_right_norm], dim=1)
            loss_con = criterion_con(contrastive_features, labels)
            
            # 5. 组合总损失
            loss = loss_cls + lambda_con * loss_con
            loss = loss / accumulation_steps

        scaler.scale(loss).backward()
        
        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        
        # 6. 记录与统计
        batch_size = left_images.size(0)
        running_loss += loss.item() * batch_size * accumulation_steps
        running_cls_loss += loss_cls.item() * batch_size
        running_con_loss += loss_con.item() * batch_size
        
        all_labels.extend(labels.cpu().numpy())
        preds_proba = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        all_preds_proba.extend(preds_proba)
        
        progress_bar.set_postfix(
            total_loss=f"{loss.item()*accumulation_steps:.4f}", 
            cls_loss=f"{loss_cls.item():.4f}", 
            con_loss=f"{loss_con.item():.4f}"
        )
        
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_cls_loss = running_cls_loss / len(dataloader.dataset)
    epoch_con_loss = running_con_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, np.round(all_preds_proba))
    
    unique_labels = np.unique(all_labels)
    epoch_auc = roc_auc_score(all_labels, all_preds_proba) if len(unique_labels) > 1 else 0.5

    return epoch_loss, epoch_cls_loss, epoch_con_loss, epoch_acc, epoch_auc


def evaluate(model, dataloader, criterion_cls, device):
    """
    修改后的评估函数，只计算分类损失。
    """
    model.eval()
    running_loss = 0.0
    all_labels, all_preds_proba = [], []
    
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Validation", unit="batch")
        for batch in progress_bar:
            left_images = batch['left_image'].to(device, non_blocking=True)
            right_images = batch['right_image'].to(device, non_blocking=True)
            ages = batch['age'].to(device, non_blocking=True)
            genders = batch['gender'].to(device, non_blocking=True)
            drinks = batch['drink'].to(device, non_blocking=True)
            smokes = batch['smoke'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)

            with autocast():
                # 评估时，我们只关心分类logits
                logits, _, _ = model(left_images, right_images, ages, genders, drinks, smokes)
                loss = criterion_cls(logits, labels)
            
            running_loss += loss.item() * left_images.size(0)
            all_labels.extend(labels.cpu().numpy())
            preds_proba = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_preds_proba.extend(preds_proba)
            
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, np.round(all_preds_proba))
    
    unique_labels = np.unique(all_labels)
    epoch_auc = roc_auc_score(all_labels, all_preds_proba) if len(unique_labels) > 1 else 0.5

    return epoch_loss, epoch_acc, epoch_auc


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 准备数据
    train_transforms = T.Compose([
        T.Resize(args.image_size),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transforms = T.Compose([
        T.Resize(args.image_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("--- Loading Training Data ---")
    train_dataset = PairedEyeDataset(
        xlsx_file=args.train_data_path, 
        transform=train_transforms
    )
    age_mean = train_dataset.age_mean
    age_std = train_dataset.age_std
    if not len(train_dataset) or not np.isfinite(age_std) or age_std <= 0:
        raise ValueError("训练样本为空或年龄标准差无效，请检查图片路径和临床字段 0/1/2。")

    print("--- Loading Validation Data ---")
    val_dataset = PairedEyeDataset(
        xlsx_file=args.val_data_path, 
        transform=val_transforms,
        age_mean=age_mean,
        age_std=age_std
    )
    
    if not len(val_dataset):
        raise ValueError("验证集没有有效样本，请检查图片路径和临床字段 0/1/2。")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # 2. 模型、损失函数、优化器
    print("--- Initializing Multi-modal Model ---")
    model = MultiModalHealNetModel(
        image_size=args.image_size,
        tile_size=args.tile_size,
        overlap=args.overlap,
        embed_dim=1024, # 根据你的RETFound模型调整
        num_classes=2
    ).to(device)

    # --- 核心修改：初始化两种损失函数 ---
    criterion_cls = FocalLoss(alpha=0.75, gamma=2.0).to(device)
    criterion_con = SupConLoss(temperature=0.1).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)

    # 3. 训练循环
    scaler = GradScaler()
    os.makedirs(args.output_dir, exist_ok=True)
    best_val_auc = 0.0
    epochs_no_improve = 0
    
    # --- 核心修改：更新history以记录所有损失 ---
    history = {
        'train_loss': [], 'train_cls_loss': [], 'train_con_loss': [],
        'train_acc': [], 'train_auc': [],
        'val_loss': [], 'val_acc': [], 'val_auc': []
    }

    print("--- Starting Training ---")
    print(f"Effective Batch Size: {args.batch_size * args.accumulation_steps}")
    print(f"Contrastive Loss Weight (lambda_con): {args.lambda_con}")
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        
        # --- 核心修改：使用正确的参数调用 train_one_epoch ---
        train_loss, train_cls_loss, train_con_loss, train_acc, train_auc = train_one_epoch(
            model, train_loader, criterion_cls, criterion_con, args.lambda_con, 
            optimizer, device, scaler, args.accumulation_steps
        )
        
        # --- 核心修改：使用正确的参数调用 evaluate ---
        val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion_cls, device)
        
        scheduler.step()

        # --- 核心修改：记录所有新的损失值 ---
        history['train_loss'].append(train_loss)
        history['train_cls_loss'].append(train_cls_loss)
        history['train_con_loss'].append(train_con_loss)
        history['train_acc'].append(train_acc)
        history['train_auc'].append(train_auc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)

        # --- 核心修改：更新打印信息 ---
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train -> Loss: {train_loss:.4f} (Cls: {train_cls_loss:.4f}, Con: {train_con_loss:.4f}), Acc: {train_acc:.4f}, AUC: {train_auc:.4f}")
        print(f"  Valid -> Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_no_improve = 0
            save_path = os.path.join(args.output_dir, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            save_clinical_config(args.output_dir, train_dataset)
            print(f"Validation AUC improved to {best_val_auc:.4f}. Model saved to {save_path}")
        else:
            epochs_no_improve += 1
            print(f"No improvement in validation AUC for {epochs_no_improve} epochs.")

        if epochs_no_improve >= args.patience:
            print(f"Early stopping triggered after {epochs_no_improve} epochs without improvement.")
            break 

    print("--- Training Finished ---")
    
    plot_path = os.path.join(args.output_dir, 'training_history.png')
    plot_history(history, plot_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Multi-modal Eye Disease Screening Model with Contrastive Loss")
    
    # 数据和输出路径
    parser.add_argument('--train-data-path', type=str, required=True, help="Path to the training metadata Excel file.")
    parser.add_argument('--val-data-path', type=str, required=True, help="Path to the validation metadata Excel file.")
    parser.add_argument('--output-dir', type=str, default='./results_M3_SupCon', help="Directory to save results and models.")
    
    # 模型相关参数
    parser.add_argument('--image_size', type=int, nargs=2, default=[2048, 1536], help="Input image size (height width).")
    parser.add_argument('--tile_size', type=int, default=512, help="Tile size for sliding window.")
    parser.add_argument('--overlap', type=float, default=0.5, help="Overlap ratio for sliding window.")

    # 训练超参数
    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs.")
    parser.add_argument('--batch-size', type=int, default=1, help="Actual batch size per GPU.")
    parser.add_argument('--accumulation-steps', type=int, default=16, help="Number of steps to accumulate gradients.")
    parser.add_argument('--lr', type=float, default=1e-5, help="Learning rate.")
    parser.add_argument('--patience', type=int, default=5, help="Epochs to wait for improvement before early stopping.")
    # --- 新增参数 ---
    parser.add_argument('--lambda-con', type=float, default=0.1, help="Weight for the supervised contrastive loss.")
    
    # 系统配置
    parser.add_argument('--num-workers', type=int, default=8, help="Number of workers for DataLoader.")
    parser.add_argument('--device', type=str, default='cuda', help="Device to use ('cuda' or 'cpu').")

    args = parser.parse_args()
    
    args.image_size = tuple(args.image_size)

    main(args)

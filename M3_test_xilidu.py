#coding=gbk
import torch
from M3_checkpoint import load_fundus_checkpoint
from torch.utils.data import DataLoader
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, classification_report, f1_score
from tqdm import tqdm
import argparse
import os
import numpy as np
from PIL import Image
import matplotlib.cm as cm

# --- 确认导入的模型和数据集与我们构建的一致 ---
from M3_model_xilidu import MultiModalHealNetModel # <-- 确保这是你最终的模型类名
from M3_datasets import PairedEyeDataset      # <-- 确保这是你最终的数据集类名

# 禁用timm库中的权重加载消息，保持输出整洁
import logging
logging.getLogger('timm').setLevel(logging.ERROR)

# ==============================================================================
# 可解释性可视化函数 (从您的模型文件中复制过来，确保脚本独立可用)
# ==============================================================================
# ==============================================================================
# 可解释性可视化函数 (从您的模型文件中复制过来，确保脚本独立可用)
# ==============================================================================
def generate_and_save_heatmap(original_image_tensor, attention_weights, grid_size, output_path, colormap=cm.jet, alpha=0.5):
    """
    根据原始图像和注意力权重生成并保存热力图。
    【已修改】:
    1. 保持原有的 [热力图] 与 [归一化图像] 融合的逻辑。
    2. 新增一个流程，用于保存 [反归一化] 后的原始图像。
    """

    # --- 流程一：按照你的原始要求，生成并保存热力图 (与归一化图像融合) ---
    
    # 1. 将图像张量(归一化的)转换为PIL Image
    # (这张图因为是归一化后转的，视觉上可能颜色不正确，但这是你希望用于融合的)
    img_pil_normalized = Image.fromarray(
        (original_image_tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    )
    
    # 2. 将一维注意力权重重塑为二维网格
    num_tiles_h, num_tiles_w = grid_size
    attention_grid = attention_weights.view(num_tiles_h, num_tiles_w).cpu().numpy()
    
    # 3. 将低分辨率的注意力网格上采样到原始图像尺寸
    attention_resized = Image.fromarray(attention_grid).resize(img_pil_normalized.size, resample=Image.BICUBIC)
    attention_heatmap = np.array(attention_resized)

    # 4. 归一化热图并应用颜色映射
    min_val = np.min(attention_heatmap)
    max_val = np.max(attention_heatmap)
    denominator = max_val - min_val
    if denominator == 0:
        heatmap_normalized = np.zeros_like(attention_heatmap)
    else:
        heatmap_normalized = (attention_heatmap - min_val) / denominator
        
    heatmap_colored = (colormap(heatmap_normalized)[:, :, :3] * 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_colored)
    
    # 5. 将热图与(归一化的)原始图像混合
    blended_img = Image.blend(img_pil_normalized, heatmap_pil, alpha=alpha)
    
    # 6. 保存结果
    blended_img.save(output_path)
    print(f"     -> Heatmap (blended with normalized) saved to '{output_path}'")

    
    # --- 流程二：(新增) 反归一化并保存真实的原始图像 ---
    
    try:
        # 定义与 T.Normalize 一致的均值和标准差
        mean = torch.tensor([0.485, 0.456, 0.406], device=original_image_tensor.device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=original_image_tensor.device).view(3, 1, 1)

        # 反归一化: (tensor * std) + mean
        denorm_tensor = original_image_tensor * std + mean
        denorm_tensor = torch.clamp(denorm_tensor, 0, 1) # 确保范围在 [0, 1]

        # 转换为 PIL Image
        img_pil_original = Image.fromarray(
            (denorm_tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        )
        
        # 生成保存路径
        base, ext = os.path.splitext(output_path)
        original_image_path = f"{base}_original{ext}" # 例如: .../viz_left.png -> .../viz_left_original.png
        
        # 保存图像
        img_pil_original.save(original_image_path)
        print(f"     -> Original (denormalized) image saved to '{original_image_path}'")
        
    except Exception as e:
        print(f"     -> ERROR saving denormalized original image: {e}")

# ==============================================================================
# 测试与可视化主函数
# ==============================================================================
def test_and_visualize(model, dataloader, device, output_dir):
    """
    在测试集上评估模型，并为指定数量的正负样本生成热图。
    """
    model.eval()
    all_labels, all_preds_proba = [], []
    
    # --- 可视化计数器 ---
    positive_viz_count = 0
    negative_viz_count = 0
    VIZ_POSITIVE_TARGET = 3
    VIZ_NEGATIVE_TARGET = 3

    # --- 从模型中获取生成热图所需的网格尺寸 ---
    grid_size = (
        model.single_eye_encoder.num_tiles_h, 
        model.single_eye_encoder.num_tiles_w
    )

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Testing", unit="batch")
        for batch in progress_bar:
            left_images = batch['left_image'].to(device, non_blocking=True)
            right_images = batch['right_image'].to(device, non_blocking=True)
            ages = batch['age'].to(device, non_blocking=True)
            genders = batch['gender'].to(device, non_blocking=True)
            drinks = batch['drink'].to(device, non_blocking=True)
            smokes = batch['smoke'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            
            # --- 常规推理，用于计算总体验证指标 ---
            logits, _, _ = model(left_images, right_images, ages, genders, drinks, smokes)
            preds_proba = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds_proba.extend(preds_proba)

            # --- 寻找并可视化特定样本 ---
            # 只有在还未找齐所需的可视化样本时，才执行此部分逻辑
            if positive_viz_count < VIZ_POSITIVE_TARGET or negative_viz_count < VIZ_NEGATIVE_TARGET:
                for i in range(left_images.size(0)):
                    label = labels[i].item()
                    
                    # --- 寻找正样本 ---
                    if label == 1 and positive_viz_count < VIZ_POSITIVE_TARGET:
                        print(f"\nFound a positive sample (Label=1) to visualize (case #{positive_viz_count+1})...")
                        # 使用 forward_with_attention 对单个样本进行推理
                        _, _, _, left_att, right_att = model.forward_with_attention(
                            left_images[i:i+1], right_images[i:i+1], ages[i:i+1], genders[i:i+1], drinks[i:i+1], smokes[i:i+1]
                        )
                        # 生成并保存热图
                        generate_and_save_heatmap(left_images[i], left_att[0], grid_size, os.path.join(output_dir, f'viz_positive_{positive_viz_count+1}_left.png'))
                        generate_and_save_heatmap(right_images[i], right_att[0], grid_size, os.path.join(output_dir, f'viz_positive_{positive_viz_count+1}_right.png'))
                        positive_viz_count += 1

                    # --- 寻找负样本 ---
                    elif label == 0 and negative_viz_count < VIZ_NEGATIVE_TARGET:
                        print(f"\nFound a negative sample (Label=0) to visualize (case #{negative_viz_count+1})...")
                        # 使用 forward_with_attention 对单个样本进行推理
                        _, _, _, left_att, right_att = model.forward_with_attention(
                            left_images[i:i+1], right_images[i:i+1], ages[i:i+1], genders[i:i+1], drinks[i:i+1], smokes[i:i+1]
                        )
                        # 生成并保存热图
                        generate_and_save_heatmap(left_images[i], left_att[0], grid_size, os.path.join(output_dir, f'viz_negative_{negative_viz_count+1}_left.png'))
                        generate_and_save_heatmap(right_images[i], right_att[0], grid_size, os.path.join(output_dir, f'viz_negative_{negative_viz_count+1}_right.png'))
                        negative_viz_count += 1
            
            # 如果已经找齐所有样本，可以提前退出循环以节省时间（如果测试集很大）
            if positive_viz_count >= VIZ_POSITIVE_TARGET and negative_viz_count >= VIZ_NEGATIVE_TARGET:
                print("\nAll required visualizations have been generated.")
                break # 如果你只想生成图片而不计算完整测试集的指标，可以取消此行注释

    # --- 计算和打印评估指标 ---
    all_preds = np.round(all_preds_proba)
    auc = roc_auc_score(all_labels, all_preds_proba)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    print("\n--- Test Set Evaluation Results ---")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Sensitivity (Recall): {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=['Negative (Class 0)', 'Positive (Class 1)']))


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    state, smoke_classes, args.age_mean, args.age_std = load_fundus_checkpoint(
        args.model_path, args.age_mean, args.age_std)

    # 1. 准备数据
    # 测试集使用和验证集相同的变换，不进行随机数据增强
    test_transforms = T.Compose([
        T.Resize(args.image_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("--- Loading Test Data ---")
    # **重要**: 测试集必须使用与训练集相同的均值和标准差进行年龄归一化
    test_dataset = PairedEyeDataset(
        xlsx_file=args.test_data_path, 
        transform=test_transforms,
        age_mean=args.age_mean,
        age_std=args.age_std,
        legacy_status=(smoke_classes == 2)
    )
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # 2. 初始化模型
    print("--- Initializing Multi-modal Model ---")
    model = MultiModalHealNetModel(
        image_size=args.image_size,
        tile_size=args.tile_size,
        overlap=args.overlap,
        embed_dim=1024, # 确保与训练时一致
        num_classes=2,
        smoke_num_classes=smoke_classes
    ).to(device)

    # 3. 加载训练好的模型权重
    model.load_state_dict(state, strict=True)
    del state

    # 4. 执行测试和可视化
    test_and_visualize(model, test_loader, device, args.output_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test and Visualize Multi-modal Eye Disease Screening Model")
    
    # 数据和模型路径
    parser.add_argument('--test-data-path', type=str, default='/root/zhihuieye/RETFound_MAE/ICD_MIL/dataset/val_smoke_drink.xlsx', help="Path to the test metadata Excel file.")
    parser.add_argument('--model-path', type=str, required=True, help="Path to the trained best_model.pth file.")
    parser.add_argument('--output-dir', type=str, default='./test_results_xilidu_pic_both', help="Directory to save test results and visualizations.")
    
    # **重要**: 年龄归一化参数，必须从训练过程中获取 clinical_config.json
    parser.add_argument('--age-mean', type=float, default=None, help="Mean of age from the training set.")
    parser.add_argument('--age-std', type=float, default=None, help="Standard deviation of age from the training set.")

    # 模型相关参数 (必须与训练时完全一致)
    parser.add_argument('--image_size', type=int, nargs=2, default=[2048, 1536], help="Input image size (height width).")
    parser.add_argument('--tile_size', type=int, default=512, help="Tile size for sliding window.")
    parser.add_argument('--overlap', type=float, default=0.5, help="Overlap ratio for sliding window.")

    # 系统配置
    parser.add_argument('--batch-size', type=int, default=4, help="Batch size for testing. Can be larger than training.")
    parser.add_argument('--num-workers', type=int, default=8, help="Number of workers for DataLoader.")
    parser.add_argument('--device', type=str, default='cuda', help="Device to use ('cuda' or 'cpu').")

    args = parser.parse_args()
    
    args.image_size = tuple(args.image_size)

    main(args)
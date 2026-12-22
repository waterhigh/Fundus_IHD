# -*- coding: utf-8 -*-
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import torchvision.transforms as T
import os
import numpy as np
from collections import Counter


def parse_ukb_status(value):
    """UKB 吸烟/饮酒：0 从不，1 已戒，2 目前。缺失、拒答和非法编码不归入 0。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number in (0, 1, 2) else None


class PairedEyeDataset(Dataset):
    """
    一个用于处理配对眼底图像和临床数据（年龄、性别、饮酒、吸烟）的PyTorch数据集类。
    专为【多模态二分类任务】设计。

    从一个Excel文件中读取数据，自动配对左右眼，并处理临床信息的缺失值。
    """
    def __init__(self, xlsx_file: str, transform=None, raw_transform=None,
                 left_eye_code: int = 21015, right_eye_code: int = 21016,
                 age_mean=None, age_std=None, legacy_status=False):
        """
        初始化数据集。
        :param xlsx_file: 包含数据信息的Excel文件路径。
        :param transform: 应用于图像的torchvision变换 (通常包括Resize, ToTensor, Normalize)。
        :param raw_transform: (新增) 一个可选的变换，仅用于生成可视化图像 (通常只有Resize, ToTensor)。
        :param left_eye_code: Excel文件中代表左眼的代码。
        :param right_eye_code: Excel文件中代表右眼的代码。
        :param age_mean: 用于年龄标准化的均值 (来自训练集)。
        :param age_std: 用于年龄标准化的标准差 (来自训练集)。
        :param legacy_status: 仅用于复现旧版两行吸烟 embedding 的权重，训练默认保留 0/1/2。
        """
        super().__init__()
        
        print(f"--- Loading Data for Multi-modal Task ---")
        print(f"Source: {xlsx_file}")

        if not os.path.exists(xlsx_file):
            raise FileNotFoundError(f"错误：找不到Excel文件 at '{xlsx_file}'")
        
        self.metadata = pd.read_excel(xlsx_file)
        self.transform = transform
        # --- 新增 ---
        # 存储用于可视化的原始图像变换
        self.raw_transform = raw_transform
        
        required_cols = ['eid', 'eye', 'path', 'label', 'age', 'gender', 'drink', 'smoke']
        for col in required_cols:
            if col not in self.metadata.columns:
                raise ValueError(f"错误：Excel文件中缺少必需的列 '{col}'。请检查文件。")

        self.samples = []
        
        total_eids = self.metadata['eid'].nunique()
        skipped_eids_count = 0
        invalid_status_count = 0
        positive_samples = 0
        ages = []

        grouped = self.metadata.groupby('eid')
        
        for eid, group_df in grouped:
            left_eye_row = group_df[group_df['eye'] == left_eye_code]
            right_eye_row = group_df[group_df['eye'] == right_eye_code]
            
            if left_eye_row.empty or right_eye_row.empty:
                skipped_eids_count += 1
                continue

            first_row = left_eye_row.iloc[0]
            
            age = first_row['age']
            gender = first_row['gender']
            drink = first_row['drink']
            smoke = first_row['smoke']
            
            if pd.isna(age) or pd.isna(gender):
                skipped_eids_count += 1
                continue

            if legacy_status:
                # 旧模型按原训练代码只把 '1' 和 'yes' 识别为 1。
                drink_val = None if pd.isna(drink) else int(str(drink).strip().lower() in ('1', 'yes'))
                smoke_val = None if pd.isna(smoke) else int(str(smoke).strip().lower() in ('1', 'yes'))
            else:
                drink_val = parse_ukb_status(drink)
                smoke_val = parse_ukb_status(smoke)
            if drink_val is None or smoke_val is None:
                invalid_status_count += 1
                skipped_eids_count += 1
                continue

            left_path = first_row['path']
            right_path = right_eye_row.iloc[0]['path']
            if not (os.path.exists(left_path) and os.path.exists(right_path)):
                skipped_eids_count += 1
                continue
                
            gender_val = 1 if str(gender).strip().lower() == 'male' else 0
            
            label = int(first_row['label'])
            
            sample_info = {
                'left_path': left_path,
                'right_path': right_path,
                'age': float(age),
                'gender': gender_val,
                'drink': drink_val,
                'smoke': smoke_val,
                'label': label,
                'eid': eid
            }
            self.samples.append(sample_info)
            
            if label == 1:
                positive_samples += 1
            ages.append(float(age))

        if age_mean is None or age_std is None:
            self.age_mean = np.mean(ages) if ages else 0
            self.age_std = np.std(ages) if ages else 1
            print(f"为该数据集计算的年龄统计: Mean={self.age_mean:.2f}, Std={self.age_std:.2f}")
            print("(提示: 验证集和测试集应使用训练集的均值和标准差进行归一化)")
        else: 
            self.age_mean = age_mean
            self.age_std = age_std

        print("--- 数据加载统计报告 ---")
        print(f"源文件中总病人 (EIDs): {total_eids}")
        print(f"因数据缺失（眼、图像、临床）被跳过的病人: {skipped_eids_count}")
        print(f"  - 其中吸烟或饮酒缺失/无效: {invalid_status_count}")
        print(f"最终有效病人样本数: {len(self.samples)}")
        print("吸烟/饮酒编码: " + ("旧权重二值映射" if legacy_status else "0=从不，1=已戒，2=目前"))
        for field in ("smoke", "drink"):
            counts = Counter(s[field] for s in self.samples)
            print(f"  - {field}: " + ", ".join(f"{i}: {counts[i]}" for i in range(2 if legacy_status else 3)))
        print(f"  - 正样本 (Label=1): {positive_samples}")
        print(f"  - 负样本 (Label=0): {len(self.samples) - positive_samples}")
        print("--------------------------")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        # ==================================================================
        # --- 主要修改区域 ---
        # 我们将返回一个更丰富的字典，包含原始图像张量用于后续可视化
        # ==================================================================
        sample_info = self.samples[idx]
        
        try:
            # 1. 以PIL格式加载图像
            left_pil_image = Image.open(sample_info['left_path']).convert('RGB')
            right_pil_image = Image.open(sample_info['right_path']).convert('RGB')
        except Exception as e:
            print(f"警告：加载eid {sample_info['eid']} 的图像失败: {e}。将尝试加载下一个样本。")
            # 递归调用以获取下一个有效样本
            return self.__getitem__((idx + 1) % len(self))

        # 2. 准备一个字典来收集所有数据
        return_dict = {}

        # 3. 应用主要的变换（带标准化），用于模型输入
        if self.transform:
            return_dict['left_image'] = self.transform(left_pil_image)
            return_dict['right_image'] = self.transform(right_pil_image)
            
        # 4. (新功能) 应用原始变换（不带标准化），用于可视化
        if self.raw_transform:
            return_dict['original_left'] = self.raw_transform(left_pil_image)
            return_dict['original_right'] = self.raw_transform(right_pil_image)
        else:
            # 如果未提供raw_transform，则默认使用主变换的结果作为备用
            # 这确保了测试脚本的兼容性
            if 'left_image' in return_dict:
                return_dict['original_left'] = return_dict['left_image']
                return_dict['original_right'] = return_dict['right_image']

        # 5. 处理临床数据并添加到字典中
        return_dict['age'] = torch.tensor([(sample_info['age'] - self.age_mean) / self.age_std], dtype=torch.float32)
        return_dict['gender'] = torch.tensor([sample_info['gender']], dtype=torch.long) 
        return_dict['drink'] = torch.tensor([sample_info['drink']], dtype=torch.long)
        return_dict['smoke'] = torch.tensor([sample_info['smoke']], dtype=torch.long)
        return_dict['label'] = torch.tensor(sample_info['label'], dtype=torch.long)
        
        return return_dict

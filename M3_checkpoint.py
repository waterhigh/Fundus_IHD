"""M3 的训练统计和推理入口共用的权重读取逻辑。"""
import json
from pathlib import Path

import torch


def save_clinical_config(output_dir, dataset):
    # 保持 best_model.pth 为原有的纯 state_dict，统计量另存到同一训练目录。
    config = {
        "smoke": {"never": 0, "former": 1, "current": 2},
        "drink": {"never": 0, "former": 1, "current": 2},
        "age_mean": float(dataset.age_mean),
        "age_std": float(dataset.age_std),
    }
    path = Path(output_dir) / "clinical_config.json"
    path.write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")


def load_fundus_checkpoint(model_path, age_mean=None, age_std=None):
    path = Path(model_path)
    if path.parent.name.startswith("3M_model_full_size_HealNet_"):
        raise ValueError("旧版 HealNet 的融合方式不同，请使用 new_Fundus_add_attention 训练的权重。")
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict) or not state:
        raise ValueError("请提供 M3 训练后的完整模型权重。")
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    smoke_key = "clinical_encoder.smoke_embedding.weight"
    drink_key = "clinical_encoder.drink_embedding.weight"
    if not {smoke_key, drink_key, "classifier.4.weight"}.issubset(state):
        raise ValueError("未找到 M3 临床编码器或分类头，请使用完整微调权重。")
    smoke_classes = state[smoke_key].shape[0]
    if smoke_classes not in (2, 3) or state[drink_key].shape[0] != 3:
        raise ValueError("不支持的吸烟/饮酒 embedding 维度。")

    # 旧权重的饮酒 embedding 虽有三行，但训练数据只用过 0/1。
    if smoke_classes == 2:
        print("检测到旧版 M3 权重：吸烟和饮酒均复现原来的二值映射（2 -> 0）。")
        mean, std = 53.76, 8.08
    else:
        print("检测到 012 权重：吸烟和饮酒均为 0=从不，1=已戒，2=目前。")
        config_path = path.with_name("clinical_config.json")
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            mean, std = config["age_mean"], config["age_std"]
        else:
            mean, std = 53.75, 8.08
            if age_mean is None or age_std is None:
                print("未找到配套 clinical_config.json，缺省年龄参数使用本地训练表的近似统计量。")
    return (state, smoke_classes, mean if age_mean is None else age_mean,
            std if age_std is None else age_std)

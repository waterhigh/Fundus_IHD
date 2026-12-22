"""new_Fundus_add_attention：双眼眼底 + 年龄、性别、吸烟和饮酒。无参数时交互输入。"""
import argparse
from datetime import datetime
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import MethodType


HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "M3_model_xilidu.py"
IMAGE_HW = (2048, 1536)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="本目录 M3_train.py 训练的完整权重，默认本目录 best_model.pth")
    parser.add_argument("--left", type=Path, help="左眼 OS 照片")
    parser.add_argument("--right", type=Path, help="右眼 OD 照片")
    parser.add_argument("--age", type=float, help="实际年龄（岁），无需标准化")
    parser.add_argument("--sex", "--gender", help="男/女或 1/0")
    parser.add_argument("--smoke", help="不吸烟/已戒烟/吸烟 或 0/1/2")
    parser.add_argument("--drink", help="不饮酒/已戒酒/饮酒 或 0/1/2")
    parser.add_argument("--age-mean", type=float, help="覆盖训练年龄均值，默认读取配套 clinical_config.json")
    parser.add_argument("--age-std", type=float, help="覆盖训练年龄标准差，默认读取配套 clinical_config.json")
    parser.add_argument("--tile-batch-size", type=int, default=4, help="每批送入 RETFound 的图块数，默认 4")
    parser.add_argument("--device", help="例如 cuda:0 或 cpu，默认优先使用 CUDA")
    parser.add_argument("--output-dir", type=Path, help="结果目录，默认 inference_results/时间戳")
    args = parser.parse_args(argv)
    current = HERE / "best_model.pth"
    if not current.is_file():
        runs = list((HERE / "3M_results").glob("3M_model_full_sized_gated_IDNet_*/best_model.pth"))
        if len(runs) == 1:
            current = runs[0]

    def ask(prompt):
        return input(prompt + "：").strip().strip('"')

    if not argv:
        default = f" [回车使用 {current}]" if current.is_file() else ""
        path = ask(f"new_Fundus_add_attention 完整权重路径{default}")
        args.model_path = Path(path) if path else None
    args.model_path = (args.model_path or current).expanduser().resolve()
    if not args.model_path.is_file():
        parser.error(f"找不到完整模型权重：{args.model_path}。请用 --model-path 指定本版训练的 best_model.pth。")
    if args.model_path.parent.name.startswith("3M_model_full_size_HealNet_"):
        parser.error("该目录为旧版 HealNet 训练结果，不能用于本版的联合注意力融合。")
    if not argv:
        args.left = Path(ask("左眼 OS 照片路径"))
        args.right = Path(ask("右眼 OD 照片路径"))
        args.age = float(ask("年龄（岁）"))
        args.sex = ask("性别（男=1，女=0）")
        args.smoke = ask("吸烟（从不=0，已戒=1，目前=2）")
        args.drink = ask("饮酒（从不=0，已戒=1，目前=2）")
    for field in ("left", "right", "age", "sex", "smoke", "drink"):
        if getattr(args, field) is None:
            parser.error(f"请提供 --{field}")
    for eye in (args.left, args.right):
        if not eye.is_file():
            parser.error(f"找不到眼底照片：{eye}")
    if args.left.samefile(args.right):
        parser.error("模型需要双眼照片，左眼 OS 和右眼 OD 不能是同一文件。")
    if not 0 < args.age <= 120:
        parser.error("年龄应在 (0,120]。")
    if args.tile_batch_size < 1:
        parser.error("--tile-batch-size 必须为正整数。")
    if args.output_dir is None:
        args.output_dir = HERE / "inference_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return args


def clinical_inputs(args, *, legacy_status=False):
    def code(value, groups):
        for i, group in enumerate(groups):
            if value.strip().lower() in group:
                return i
        raise ValueError(f"未知输入 {value!r}，请使用 " + " / ".join(g[0] for g in groups))

    sex = code(args.sex, [("女", "0", "female", "f"), ("男", "1", "male", "m")])
    smoke = code(args.smoke, [("不吸烟", "0", "从不吸烟", "never"), ("已戒烟", "1", "戒烟", "former"),
                              ("吸烟", "2", "目前吸烟", "current")])
    drink = code(args.drink, [("不饮酒", "0", "从不饮酒", "never"), ("已戒酒", "1", "戒酒", "former"),
                              ("饮酒", "2", "目前饮酒", "current")])
    if legacy_status:
        smoke, drink = int(smoke == 1), int(drink == 1)
    return dict(age=(args.age - args.age_mean) / args.age_std, sex=sex, smoke=smoke, drink=drink)


def load_model(args, device):
    import torch
    from M3_checkpoint import load_fundus_checkpoint

    # 只导入脚本同目录的模型。独立加载以便替换初始化工厂，不改训练代码。
    spec = importlib.util.spec_from_file_location("M3_model_xilidu", MODEL_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def forward_tiles(backbone, tiles):
        # models_vit.forward_features 已做全局池化，避免 timm 再次池化。
        return torch.cat([backbone.forward_features(x).squeeze(1)
                          for x in tiles.split(args.tile_batch_size)], dim=0)

    def make_backbone(_path):
        # 完整微调权重包含 RETFound，不读取模型文件中写死的 Linux 预训练路径。
        net = module.RETFound_mae(img_size=224, num_classes=0, global_pool=True)
        net.forward = MethodType(forward_tiles, net)
        return net

    module.get_retfound_model = make_backbone
    state, smoke_classes, args.age_mean, args.age_std = load_fundus_checkpoint(
        args.model_path, args.age_mean, args.age_std)
    if not math.isfinite(args.age_mean) or not 0 < args.age_std < math.inf:
        raise ValueError("请检查训练年龄均值和标准差。")
    model = module.MultiModalHealNetModel(image_size=IMAGE_HW, tile_size=512, overlap=0.5,
                                          smoke_num_classes=smoke_classes)
    model.load_state_dict(state, strict=True)
    del state
    return model.eval().to(device)


def read_eye(path):
    from PIL import Image
    import torchvision.transforms as T

    with Image.open(path) as src:
        image = src.convert("RGB")
    # 可视化使用未标准化的 RGB，保留视野的宽高比，避免高分辨率 TIFF 占用过多内存。
    tensor = T.ToTensor()(T.Resize(IMAGE_HW)(image))
    tensor = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(tensor)
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    return image, tensor.unsqueeze(0)


def attention_map(grid, encoder, size):
    """在各滑窗的实际中心之间做双线性插值，边缘延用最外一行/列的值。"""
    import numpy as np
    from PIL import Image

    step = encoder.stride
    h, w = encoder.image_size
    # 补边后第一个图块中心在网格坐标 1.5，对应模型图像坐标 tile_size/2。
    start = 1.5 - encoder.tile_size / (2 * step)
    box = (start, start, start + w / step, start + h / step)
    padded = Image.fromarray(np.pad(grid, 1, mode="edge"))
    return np.asarray(padded.resize(size, Image.Resampling.BILINEAR, box=box))


def save_images(folder, images, grids, encoder, score, variant):
    import numpy as np
    from PIL import Image
    from matplotlib import cm, colors
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    lo, hi = float(np.min(grids)), float(np.max(grids))
    if hi - lo < 1e-7:  # 均匀注意力不能放大成虚假热点
        lo, hi = 0.0, 2.0 / grids[0].size
    scale = cm.ScalarMappable(norm=colors.Normalize(lo, hi), cmap="turbo")
    fig = Figure(figsize=(11, 9), layout="constrained")
    axes = fig.subplots(2, 2)
    fig.suptitle(f"{variant}    |    Class 1 score: {score:.4f}", fontsize=17)
    for row, (side, eye) in enumerate((("left", "OS"), ("right", "OD"))):
        rgb, grid = images[row], grids[row]
        values = attention_map(grid, encoder, rgb.size)
        color = Image.fromarray(scale.to_rgba(values, bytes=True)).convert("RGB")
        overlay = Image.blend(rgb, color, 0.48)
        overlay.save(folder / f"{side}_attention.png")
        for ax, picture, title in zip(axes[row], (rgb, overlay), ("Fundus", "MIL attention")):
            ax.imshow(picture)
            ax.set_title(f"{side.title()} ({eye})  /  {title}", fontsize=13)
            ax.axis("off")
    bar = fig.colorbar(scale, ax=axes[:, 1], shrink=0.82, pad=0.03, aspect=35)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    bar.set_label("Tile weight  /  normalized separately per eye")
    fig.savefig(folder / "attention.png", dpi=160)
    fig.clear()


def run(args):
    variant = "new_Fundus_add_attention"
    print(f"模型：{MODEL_FILE}\n权重：{args.model_path}", flush=True)
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        raise ValueError(f"请指定空的输出目录，避免覆盖已有结果：{args.output_dir}")

    import torch
    import numpy as np

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"设备：{device}，正在读取双眼照片...", flush=True)
    left, x_left = read_eye(args.left)
    right, x_right = read_eye(args.right)
    print("正在加载完整模型...", flush=True)
    model = load_model(args, device)
    legacy = model.clinical_encoder.smoke_embedding.num_embeddings == 2
    clinical = clinical_inputs(args, legacy_status=legacy)
    print(f"模型临床输入：{clinical}", flush=True)
    encoder = model.single_eye_encoder
    print("权重严格匹配，正在推理...", flush=True)
    with torch.inference_mode():
        features = {k: torch.tensor([[v]], device=device, dtype=torch.float32 if k == "age" else torch.long)
                    for k, v in clinical.items()}
        logits, _, _, att_l, att_r = model.forward_with_attention(
            left_eye_img=x_left.to(device), right_eye_img=x_right.to(device), **features)
        probs = logits.softmax(dim=1)[0].cpu().tolist()
        grids = torch.cat((att_l, att_r)).reshape(2, encoder.num_tiles_h, encoder.num_tiles_w).cpu().numpy()
    if not np.isfinite(probs).all() or not np.isfinite(grids).all() or not np.allclose(grids.sum((1, 2)), 1):
        raise RuntimeError("模型输出无效，请检查输入与权重。")
    result = {
        "model": variant, "model_file": str(MODEL_FILE), "checkpoint": str(args.model_path),
        "status_encoding": "legacy_binary" if legacy else "ukb_012",
        "inputs": {k: getattr(args, k) for k in ("left", "right", "age", "sex", "smoke", "drink")},
        "age_mean": args.age_mean, "age_std": args.age_std, "model_clinical": clinical,
        "logits": logits[0].cpu().tolist(), "probabilities": probs,
        "positive_score": probs[1], "threshold": 0.5, "predicted_class": int(probs[1] >= 0.5),
        "image_hw": IMAGE_HW, "tile_size": encoder.tile_size, "stride": encoder.stride,
        "left_attention": grids[0].tolist(), "right_attention": grids[1].tolist(),
    }
    folder = args.output_dir.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    save_images(folder, (left, right), grids, encoder, probs[1], variant)
    (folder / "prediction.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8")
    print(f"阳性分数：{probs[1]:.8f}  预测类别：{result['predicted_class']}（阈值 0.5）")
    print(f"双眼热力图：{folder / 'attention.png'}\n预测与原始权重：{folder / 'prediction.json'}")


if __name__ == "__main__":
    try:
        run(parse_args(sys.argv[1:]))
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        sys.exit(f"推理失败：{exc}")

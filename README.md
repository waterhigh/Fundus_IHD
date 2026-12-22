# Fundus_IHD — new_Fundus_add_attention

双眼眼底彩照 + 临床特征（年龄、性别、吸烟、饮酒）的二分类模型训练代码。

本目录是 `Fundus_OCT_UKB/core/new_Fundus_add_attention`（012 编码版）的干净代码快照，
包含完成一次训练所需的全部源码、环境依赖与使用说明。
**不包含**数据集、RETFound 预训练权重、训练得到的 checkpoint、日志和推理结果。

> 任务约定：`label=1` 为有病，`label=0` 为无病。模型输出 2 类 logits，
> `softmax(logits)[:, 1]` 即阳性分数，默认阈值 0.5。

---

## 1. 模型一句话概括

`MultiModalHealNetModel` 把「左眼图像特征、右眼图像特征、临床特征」三种模态 token
送入 2 层 HealNet 交叉注意力融合器，再用 MLP 分类头输出 2 类预测。
训练目标是 `Focal Loss + 0.1 × 监督对比损失（SupCon）`。

### 1.1 前向结构

```
左眼眼底 (3×2048×1536) ──滑动窗 512/步长 256──► 35 个 tile ──► 每个 tile 缩到 224×224
     └─► RETFound ViT-L/16 (24 层, 1024 维) × 35 ──► Linear 1024 ──► 7×5=35 个 patch 特征
     └─► + 可学习 2D 位置编码 (pos_embed_h 7×1 + pos_embed_w 1×5, 1024 维)
     └─► 门控 AttentionMIL (hidden 256) ──► 左眼特征 1024 维
右眼走同一套单眼编码器（权重共享） ──► 右眼特征 1024 维

年龄(标准化) + 性别(emb 16) + 吸烟(emb 16) + 饮酒(emb 16)
     └─► MLP(49→128→1024) ──► 临床特征 1024 维

融合器 IDNetFusion (2 层 HealNetFusionLayer，8 头)：
    memory = concat(左眼, 右眼, 临床)   [B, 3, 1024]
    共享隐向量 s 作为 query，依次经过 attn_left / attn_right / attn_clinical
    每次 cross-attention 都读取全部三个模态 token，随后 residual + FFN
    ──► 融合表征 1024 维

分类头: LayerNorm → Linear(1024→512) → ReLU → Dropout(0.5) → Linear(512→2)
辅助投影头 (仅训练 SupCon 用): Linear(1024→512) → ReLU → Linear(512→256)
```

- 单眼编码器 `SAMEnhancedEncoder` 的 RETFound 骨干是 `models_vit.py` 里的 `RETFound_mae`
  （ViT-L/16，embed_dim=1024，depth=24，num_heads=16，img_size=224，global_pool=True）。
- 滑窗：`image_size=(2048, 1536)`（高, 宽），`tile_size=512`，`overlap=0.5` →
  `stride = 256` → `(2048-512)/256+1 = 7`，`(1536-512)/256+1 = 5`，共 **35 个 tile**。
- 融合细节：**三个 cross-attention 使用同一份 `memory = [左眼, 右眼, 临床]`**
  （`HealNetFusionLayer.forward`，`M3_model_xilidu.py`），这是本版
  `new_Fundus_add_attention` 与旧版 `only_fundus` 最重要的结构区别。
- 吸烟、饮酒各为 **0/1/2 三分类** 的 embedding（3 行），不再是旧版的二值。
- 训练保存的 `state_dict` 共 **394 个张量、约 3.818 亿参数**，对应 checkpoint 约 1.46 GB。

### 1.2 输入与编码

| 输入 | 编码 |
|---|---|
| `age` | 实数年龄 → 用训练集 age 的 mean/std 标准化：`(age - age_mean) / age_std` |
| `gender` | 字符串 `'male'`（不区分大小写）= 1，其余 = 0（数据集里只有 `Male`/`Female`） |
| `smoke` | `0=不吸烟(从不)`，`1=已戒烟`，`2=现在吸烟` |
| `drink` | `0=不饮酒(从不)`，`1=已戒酒`，`2=现在饮酒` |
| 眼底图像 | PIL 读 RGB → `Resize((2048,1536))` → 训练加 `RandomHorizontalFlip` 与 `ColorJitter(0.2,0.2)` → `ToTensor` → ImageNet 归一化 |

> 注意：`T.Resize(image_size)` 的 `(2048, 1536)` 是 **(高, 宽)**。
> 新版 `new_Fundus_add_attention` 的 Dataset **不做**旧版的 ImageOps.fit 裁剪与黑块遮罩，
> 直接 Resize（会拉伸原始宽高比），训练/验证/推理必须保持一致。

---

## 2. 文件说明

| 文件 | 作用 |
|---|---|
| `M3_train.py` | **训练入口**：读数据、建模型、Focal+SupCon 训练、验证 AUC、早停、保存 |
| `M3_model_xilidu.py` | 模型定义：`SAMEnhancedEncoder`、`AttentionMIL`、`HealNetFusionLayer`、`IDNetFusion`、`ClinicalFeatureEncoder`、`MultiModalHealNetModel` |
| `M3_datasets.py` | `PairedEyeDataset`：读 xlsx、按 eid 配对左右眼、年龄归一化、吸烟/饮酒 0/1/2 编码 |
| `M3_checkpoint.py` | 训练/推理共用：保存 `clinical_config.json`、读取权重并自动识别旧/新编码、年龄参数 |
| `models_vit.py` | RETFound ViT-L/16 定义（`RETFound_mae`） |
| `M3_train.sh` | Linux 启动脚本示例（nohup 后台训练，自动生成实验名和日志） |
| `infer_fundus.py` | （可选）单例双眼推理 + Attention 热力图，输出 `attention.png` 等 |
| `M3_test_xilidu.py` | （可选）批量测试集评估 + 热力图 |
| `run_fundus.cmd` | （可选）Windows 上运行 `infer_fundus.py` 的包装 |
| `IDNet_Fusion.py` | 历史文件，训练流程并未 import 它；实际用 `M3_model_xilidu.py` 内的类 |
| `requirements.txt` | Python 依赖 |
| `README.md` | 本文件 |

**训练最少只需要**：`M3_train.py`、`M3_model_xilidu.py`、`M3_datasets.py`、
`M3_checkpoint.py`、`models_vit.py` 五个 `.py` 文件，加上由你准备的 xlsx 与 RETFound 权重。

---

## 3. 运行环境

本机验证环境（Windows，仅供参考）：

- Python **3.9.19**
- PyTorch **1.13.1+cu117**，torchvision 0.14.1+cu117
- timm 1.0.12，einops 0.8.1，numpy 1.26.4
- pandas 2.2.3，openpyxl 3.1.4，scikit-learn 1.5.0
- matplotlib 3.9.0，Pillow 10.3.0，tqdm 4.66.4

建议在带 **NVIDIA GPU + CUDA** 的 Linux 服务器上跑训练。

```bash
conda create -n fundus_ihd python=3.9 -y
conda activate fundus_ihd
# 按服务器 CUDA 版本安装 PyTorch（下面是本机用过的 CUDA 11.7 组合）
pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
```

`M3_train.py` 使用 `torch.cuda.amp.autocast` 与 `GradScaler`，默认 `--device cuda`。
CPU 上也能启动但会非常慢，不建议。

---

## 4. 数据准备（必看）

### 4.1 输入文件

训练需要 **两个 Excel 文件**（`.xlsx`）：训练集和验证集。`M3_train.py` 用
`pandas.read_excel` 读取，因此两个文件后缀必须是 `.xlsx`。

每行是 **一只眼睛**；同一次检查的左右眼通过 `eid` 分组配对。
**必须包含以下 8 列**（`PairedEyeDataset` 会检查）：

| 列名 | 类型 | 说明 |
|---|---|---|
| `eid` | int / str | 每例患者的检查 ID，左右眼两行相同 |
| `eye` | int | 眼别代码：**21015=左眼 OS，21016=右眼 OD**（必须与这两个值完全相等） |
| `path` | str | 该眼底图在本机的 **绝对路径**，需真实存在 |
| `label` | 0/1 | 0=无病，1=有病（二分类） |
| `age` | float | 实际年龄（岁），不要预先标准化；不能缺失 |
| `gender` | str | `Male` / `Female`（`male` 不区分大小写 → 1；其余 → 0） |
| `drink` | 0/1/2 | 饮酒：0=从不，1=已戒，2=现在；不能缺失 |
| `smoke` | 0/1/2 | 吸烟：0=从不，1=已戒，2=现在；不能缺失 |

示例（真实行看起来可以是这样）：

| eid | eye | path | label | age | gender | drink | smoke |
|---|---|---|---|---|---|---|---|
| 1100335 | 21015 | /data/fundus/1100335_21015.png | 0 | 67 | Female | 2 | 0 |
| 1100335 | 21016 | /data/fundus/1100335_21016.png | 0 | 67 | Female | 2 | 0 |
| 1100387 | 21015 | /data/fundus/1100387_21015.png | 0 | 56 | Male | 2 | 1 |
| 1100387 | 21016 | /data/fundus/1100387_21016.png | 0 | 56 | Male | 2 | 1 |

### 4.2 采样/配对规则（代码行为）

- 按 `eid` 分组；每组要求至少有一行 `eye==21015` 和一行 `eye==21016`。
- 左眼取 `eye==21015` 的**第一行**，右眼取 `eye==21016` 的**第一行**。
- 同一组的临床字段（age/gender/drink/smoke/label）**以左眼第一行为准**。
- 左右眼任一图像文件 `os.path.exists` 失败 → 该 eid 被跳过并计数。
- `age` 或 `gender` 缺失 → 跳过；`smoke` / `drink` 必须能转成 **0/1/2**，否则跳过并打印
  “其中吸烟或饮酒缺失/无效”的数量。**新版不会再把缺失/非法状态填成 0。**
- 训练集上 `np.mean(age)`、`np.std(age)`（总体标准差）在 **有效样本** 上计算；
  验证集用同一组 mean/std。
- `label` 必须能 `int()` 转成 0/1。

### 4.3 数据清洗建议

- 先检查所有 `path` 是否存在、是否可被 PIL 打开、左右眼是否成对。
- `smoke` / `drink` 若原始是中文或 UKB 文本编码，请先转成 0/1/2：
  不吸烟→0，已戒烟→1，吸烟→2；不饮酒→0，已戒酒→1，饮酒→2。
- 若你的 Excel 里路径是 Windows 路径（如 `I:/...`），在 Linux 服务器上请把 `path`
  改写成服务器上的真实路径（数据表是普通 xlsx，改路径列即可）。
- 验证集必须同时有 0 和 1 两类；验证集只有一类时 AUC 恒为 0.5，不能用于选模型。

---

## 5. RETFound 预训练权重（训练前必改）

`M3_model_xilidu.py` 的 `SAMEnhancedEncoder.__init__` 里有一行**硬编码**的预训练权重路径：

```python
self.transformer_backbone = get_retfound_model(
    "/home/eyeuser/link2zhihuieye/RETFound_MAE/RETfound_weights/RETFound_mae_natureCFP.pth"
)
```

训练开始前请二选一：

1. 直接编辑 `M3_model_xilidu.py`，改成服务器上 `RETFound_mae_natureCFP.pth` 的路径；
2. 或者在那个路径建立软链接/复制文件：

```bash
mkdir -p /home/eyeuser/link2zhihuieye/RETFound_MAE/RETfound_weights
ln -s /实际路径/RETFound_mae_natureCFP.pth \
      /home/eyeuser/link2zhihuieye/RETFound_MAE/RETfound_weights/RETFound_mae_natureCFP.pth
```

权重来自 RETFound 官方仓库 <https://github.com/rmaphoh/RETFound_MAE>
（文件约 3.8 GB，不是本仓库的 `best_model.pth`）。
`get_retfound_model()` 会 `torch.load(...)` 后取 `checkpoint['model']`。
找不到文件会直接 `FileNotFoundError`。

> 训练保存的 `best_model.pth` 里已经包含微调后的 RETFound 骨干；
> 做推理时不需要再次加载上面这个预训练文件。
> 注意：训练阶段的 `M3_train.py` **会**通过模型构造函数调用 `get_retfound_model`，
> 所以没有 RETFound 预训练权重就无法开始训练。

---

## 6. 开始训练

### 6.1 直接命令行运行（推荐先这样跑）

进入代码目录，把路径换成你的真实路径：

```bash
cd new_Fundus_add_attention

python -u M3_train.py \
  --train-data-path /data/ihd/train.xlsx \
  --val-data-path   /data/ihd/val.xlsx \
  --output-dir      ./3M_results/3M_model_full_sized_gated_IDNet_lr1e-5_bs4_ep50 \
  --epochs 50 --batch-size 4 --lr 1e-5 \
  --patience 5 --lambda-con 0.1 --num-workers 8 --device cuda
```

- 上面的 `--epochs 50 --batch-size 4 --lr 1e-5` 与已记录实验名
  `3M_model_full_sized_gated_IDNet_lr1e-5_bs4_ep50_20261207_154221` 对齐；
  其余超参沿用 `M3_train.py` 的默认值（accumulation-steps=16 等）。
- 若显存不足：减小 `--batch-size`，同时增大 `--accumulation-steps` 保持有效 batch 规模
  （`有效 batch = batch-size × accumulation-steps`；默认 1×16=16，上面配置是 4×16=64）。
- 多卡？本代码没有 DDP 封装，只使用 `CUDA_VISIBLE_DEVICES` 指定的一张卡。
- Windows 下如果 DataLoader 卡住，加 `--num-workers 0`。

### 6.2 用 Bash 脚本后台跑

`M3_train.sh` 是可编辑的启动示例，先把这几行改成你的实际值：

```bash
export CUDA_VISIBLE_DEVICES=5        # 你的 GPU 编号
RUN_NAME="3M_model_full_sized_gated_IDNet_smoke012_drink012"
TRAIN_DATA_PATH="/path/to/train.xlsx"
VAL_DATA_PATH="/path/to/val.xlsx"
```

然后：

```bash
bash M3_train.sh
# 等价于：nohup python M3_train.py --train-data-path ... --val-data-path ... \
#         --output-dir ./3M_results/<实验名> --epochs 50 --batch-size 4 --lr 1e-5 \
#         > ./3M_logs/<实验名>.log 2>&1 &
tail -f ./3M_logs/<实验名>.log
```

### 6.3 命令行参数（`M3_train.py` 默认值）

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--train-data-path` | 必填 | 训练 xlsx |
| `--val-data-path` | 必填 | 验证 xlsx |
| `--output-dir` | `./results_M3_SupCon` | 输出目录（`os.makedirs` 自动创建） |
| `--epochs` | 100 | 训练轮数 |
| `--batch-size` | 1 | 每步实际送入 GPU 的检查数（每检查 2 眼） |
| `--accumulation-steps` | 16 | 梯度累积步数 |
| `--lr` | 1e-5 | AdamW 初始学习率 |
| `--patience` | 5 | 验证 AUC 连续无提升的容忍轮数（早停） |
| `--lambda-con` | 0.1 | SupCon 损失权重 λ |
| `--image_size` | 2048 1536 | 输入图像 (高, 宽) |
| `--tile_size` | 512 | 滑窗大小 |
| `--overlap` | 0.5 | 滑窗重叠率（stride=256） |
| `--num-workers` | 8 | DataLoader worker 数 |
| `--device` | cuda | 推理/训练设备 |

### 6.4 训练流程

1. **数据**：先建 `train_dataset`（计算 age 统计），再用同样 mean/std 建 `val_dataset`；
   两者使用不同的 transform（训练带随机增强，验证不增强）。
2. **损失**：
   - 分类：`FocalLoss(alpha=0.75, gamma=2.0)`（正类加权 0.75，负类 0.25；输出 logits 2 类）；
   - 对比：`SupConLoss(temperature=0.1)`，对左右眼 `z_left`、`z_right` 做 L2 归一化，
     堆成两个 view（`[B, 2, 256]`）作监督对比学习；
   - 总损失：`loss = focal_loss + lambda_con × supcon_loss`，再除以 `accumulation_steps`
     做梯度累积。反向使用 `GradScaler`，梯度裁剪 1.0。
3. **优化器**：AdamW(lr=args.lr, weight_decay=1e-4)；
   `CosineAnnealingLR(T_max=args.epochs, eta_min=1e-7)`，每个 epoch `step()` 一次。
4. **每轮**：训练一个 epoch → 在验证集上算 loss/acc/AUC（用 softmax 阳性概率）→ 打印
   train/val 的 loss、acc、AUC。
5. **模型选择**：验证集 **ROC-AUC 更高** 时保存 `best_model.pth` 和 `clinical_config.json`，
   否则 `epochs_no_improve += 1`；累计达到 `--patience` 提前结束。
   `accuracy` 用 `np.round(prob)`（阈值 0.5）。
6. **结束**：保存 `training_history.png`（3 个子图：loss、acc、AUC）。

### 6.5 输出文件

在 `--output-dir` 下：

| 文件 | 内容 |
|---|---|
| `best_model.pth` | 最优验证 AUC 的 `state_dict`（纯 PyTorch state_dict，约 1.46 GB） |
| `clinical_config.json` | 训练集 `age_mean` / `age_std`，以及 smoke/drink 编码说明（0/1/2） |
| `training_history.png` | 各 epoch 的 loss / acc / AUC 曲线 |
| `3M_logs/<实验名>.log` | 仅 `M3_train.sh` 方式下：完整 stdout 日志 |

- `clinical_config.json` 必须和 `best_model.pth` 一起保留：**推理时年龄归一化要用训练集的
  mean/std**；`M3_checkpoint.load_fundus_checkpoint` 会自动读取。
- 当前训练脚本**不保存** optimizer/scheduler/epoch 状态，**不支持断点续训**；
  只保存 `best_model.pth`（没有 `last_model.pth`）。中断后需要重新训练。
- 若需要每轮指标明细，请从 stdout 日志里保留，代码目前不另写 history CSV。

---

## 7. 可选：单例推理与 Attention 热力图

训练好后可以用 `infer_fundus.py` 对单个患者做一次推理，输出双眼 Attention 热图：

```bash
python -u infer_fundus.py \
  --model-path ./3M_results/3M_model_full_sized_gated_IDNet_lr1e-5_bs4_ep50/best_model.pth \
  --left  /data/ihd/P0001N1/OS_fundus_P0001N1_1.tiff \
  --right /data/ihd/P0001N1/OD_fundus_P0001N1_1.tiff \
  --age 51 --sex 女 --smoke 0 --drink 0 \
  --output-dir ./inference_results/P0001N1
```

- 也可以不带任何参数运行（交互式逐项输入），或在 Windows 下用 `run_fundus.cmd`。
- `--sex` 接受 男/女 或 1/0；`--smoke` / `--drink` 接受 不吸烟/已戒烟/吸烟、不饮酒/已戒酒/饮酒
  或 0/1/2（按当前新版训练编码：0=从不，1=已戒，2=现在）。
- 默认读取权重同目录的 `clinical_config.json`（age_mean/age_std）；
  找不到时可用 `--age-mean` / `--age-std` 手动指定。
- 输出目录（必须不存在或为空）：`attention.png`（2×2：双眼原图+热图+色标）、
  `left_attention.png`、`right_attention.png`、`prediction.json`
  （含 logits、两类概率、阳性分数、35 个 tile 的注意力权重）。
- `--tile-batch-size` 控制一次送进 RETFound 的 tile 数（默认 4），显存小可设为 1；
  `--device cpu` 可强制用 CPU。

批量测试可用 `M3_test_xilidu.py`（`--test-data-path`、`--model-path`、`--output-dir`），
它复用同一个 Dataset 与模型，并按真实标签计算 AUC/Acc/敏感度/特异度等。

---

## 8. 已知注意事项（重要）

1. **旧版权重不兼容**：`only_fundus` 的旧 HealNet 权重（目录名
   `3M_model_full_size_HealNet_...`）的融合方式不同，且 smoke embedding 只有 2 行。
   本版默认 3 类吸烟/饮酒 embedding 训练出的权重才是本仓库的目标产物。
   `M3_checkpoint.load_fundus_checkpoint` 会自动区分旧/新权重并拒绝旧 HealNet 目录。
2. **可能在读图异常时静默换样本**：`PairedEyeDataset.__getitem__` 在 PIL 打开失败时会
   递归调用 `self.__getitem__((idx+1) % len(self))`，用下一条样本顶替当前样本。
   训练前请保证所有图片可读（或自行修改此处抛错）。数据初始化阶段只检查 `os.path.exists`。
3. **验证集用法**：模型选择（best checkpoint）和早停都使用验证集 AUC；如果需要最终报告的
   无偏性能，请另备一个测试集，不要用验证集报告最终结果。
4. **`M3_train.sh` 里仍写死了仓库原作者的服务器路径**（`/home/eyeuser/...`、
   `CUDA_VISIBLE_DEVICES=5`）。直接 `bash M3_train.sh` 前必须改这些变量。
5. **`M3_model_xilidu.py` 编码是 GBK**（首行 `#coding=gbk`），请用支持 GBK 的编辑器打开；
   其他文件为 UTF-8。若在 Linux 下用 `cat`/diff 觉得乱码是正常现象。
6. **`M3_train.py` 假设可能很大**：一条样本一次前向需要 2 眼 × 35 tile 的 ViT-L 前向，
   显存与时间开销大；`--batch-size 4` 约需大显存 GPU（根据服务器调整）。
7. **图片路径**：直接使用 xlsx `path` 列，没有路径前缀替换参数；服务器挂载位置不同时，
   请改 xlsx 或在挂载点建软链接。
8. 早停/保存条件：`best_val_auc` 初值 0.0；验证 AUC 必须**严格大于**当前最好值才会保存。
   如果验证集只有单一类别，AUC 恒为 0.5，会一直按 0.5 选模型（无意义）。

---

## 9. 本仓库的来源与未包含内容

- 来源目录：`Fundus_OCT_UKB/core/new_Fundus_add_attention`（本地）。
- 随仓库提供：`M3_train.py`、`M3_model_xilidu.py`、`M3_datasets.py`、`M3_checkpoint.py`、
  `models_vit.py`、`M3_train.sh`、`infer_fundus.py`、`M3_test_xilidu.py`、
  `run_fundus.cmd`、`IDNet_Fusion.py`、`requirements.txt`、`README.md`。
- **未上传**（体积大或涉及数据）：
  - 数据集 xlsx 与眼底图片；
  - RETFound 预训练权重 `RETFound_mae_natureCFP.pth`（约 3.8 GB）；
  - 训练产物目录与 `best_model8143.pth`（约 1.46 GB）、`training_history.png`、
    `inference_results/`、`*.zip` 等。
- 需要重新训练时，从第 3 节的环境 + 第 4 节的数据 + 第 5 节的 RETFound 权重开始即可。

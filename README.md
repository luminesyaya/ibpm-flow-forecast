# Cylinder Flow DiT

基于扩散 Transformer (DiT) 的圆柱绕流时空场预测。

## 项目简介

使用 **时空扩散 Transformer** 对低雷诺数圆柱绕流（卡门涡街）进行端到端的流场预测。给定单帧 (U₀, V₀) 和圆柱几何信息（SDF），模型能一次性生成未来 T 帧的完整速度场。

### 核心特性

- **时空联合建模**：空间注意力 + 时间注意力，一次性预测多帧
- **双预测模式**：
  - ε-prediction：预测噪声，经典 DDPM 范式
  - v-prediction：预测速度项，高噪声区间更稳定
- **物理感知损失**：在扩散 loss 基础上加入涡量结构约束
- **Respace 加速采样**：支持 DDIM 风格的少步推理
- **Re 条件生成**：雷诺数作为物理条件注入 AdaLN，支持多 Re 泛化

## 项目结构

```
cylinder-flow-dit/
├── data/
│   └── dataset.py              # 数据集：IBPM加载、SDF生成、归一化
├── models/
│   ├── dit.py                  # 主干网络：DiT + DDPM调度器
│   ├── physics.py              # 物理算子：涡量、能谱、散度
│   ├── losses.py               # ε-prediction 物理感知损失
│   └── losses_v_prediction.py  # v-prediction 物理感知损失
├── train.py                    # ε-prediction 训练脚本
├── train_py_v_prediction.py    # v-prediction 训练脚本
├── sample.py                   # ε-prediction 推理脚本
├── sample_v_prediction.py      # v-prediction 推理脚本
├── evaluate.py                 # 评估：RMSE、涡量对比、能谱
├── diagnose_denoise_v_prediction.py.py  # v-prediction 去噪诊断
├── preprocess.py               # 数据预处理：Tecplot → npy
├── utils.py                    # 共享工具函数
├── default.yaml                # 全局配置文件
└── requirement.txt             # Python 依赖
```

## 快速开始

### 环境安装

```bash
pip install -r requirement.txt
```

主要依赖：`torch>=2.0`, `einops`, `numpy`, `scipy`, `matplotlib`, `pyyaml`

### 数据准备

IBPM 仿真逐帧 npy 格式：
```
processed_npy/
    ibpm00000.npy   # (2, 192, 192)
    ibpm00001.npy
    ...
```

或使用 `preprocess.py` 将 Tecplot ASCII 转为 npy：
```bash
python preprocess.py --input_dir data_final_192_150/ \
    --output_dir data_processed/Re150/ --nx 192 --ny 192
```

### 训练

编辑 `default.yaml` 配置数据路径和超参数，然后：

```bash
# ε-prediction 训练
python train.py --config default.yaml

# v-prediction 训练
python train_py_v_prediction.py --config default.yaml

# 续训
python train.py --config default.yaml --resume checkpoints/last.pth
```

### 推理

```bash
# 从数据集取样本推理
python sample.py --config default.yaml --ckpt checkpoints/best.pth \
    --sample_idx 0 --split test --ddim_steps 50 --out_dir outputs/

# 自定义单帧条件
python sample.py --config default.yaml --ckpt checkpoints/best.pth \
    --condition_npy my_frame.npy --re 150 --out_dir outputs/
```

### 评估

```bash
python evaluate.py --config default.yaml --ckpt checkpoints/best.pth \
    --output results/
```

## 模型架构

```
Condition (3,H,W)          Noisy Flow (T,2,H,W)
      │                           │
  PatchEmbed(3)              PatchEmbed(2)
      │                           │
      └──── Prefix Concat ────────┘
                  │
        + Spatial Pos Embed
        + Temporal Pos Embed
                  │
        STBlock × depth  ←── AdaLN(Re, timestep)
        (Spatial Attn → Temporal Attn → MLP)
                  │
           PatchUnEmbed
                  │
          Output (T,2,H,W)
```

## 损失函数

```
L_total = L_diff + λ_vort × L_vort

L_diff  = MSE(预测, 目标)          在噪声/v空间
L_vort  = MSE(ω(x₀_pred), ω(x₀_true))  涡量结构约束
```

其中 x₀ 从预测结果反推：
- ε-prediction：`x₀ = (x_t − √(1-ᾱ)·ε) / √ᾱ`
- v-prediction：`x₀ = √ᾱ·x_t − √(1-ᾱ)·v`

## 配置说明

主要配置项见 `default.yaml`：

| 参数 | 说明 | 默认值 |
|---|---|---|
| `img_size` | 网格分辨率 | 192 |
| `patch_size` | Patch 大小 | 8 |
| `embed_dim` | Token 维度 | 256 |
| `depth` | STBlock 层数 | 4 |
| `T_pred` | 预测帧数 | 20 |
| `diff_steps` | 扩散步数 | 1000 |
| `lambda_vort` | 涡量 loss 权重 | 0.1 |
| `grad_accum_steps` | 梯度累积 | 2 |

## License

MIT

"""
推理脚本 —— epsilon-prediction 版本（使用共享工具函数）
═══════════════════════════════════════════════════════════
用法示例：

  # 1) 用数据集中某个真实样本做条件，预测后与真值对比并存图/npy
  python sample.py --config configs/default.yaml \
      --ckpt checkpoints/best.pth \
      --sample_idx 0 --split test \
      --out_dir outputs/sample_000

  # 2) 自己指定一帧 (U0,V0) 作为条件做纯推理（无真值对比）
  python sample.py --config configs/default.yaml \
      --ckpt checkpoints/best.pth \
      --condition_npy my_frame.npy \
      --re 150 \
      --out_dir outputs/custom_run

  # 3) DDIM 加速采样（默认走完整 1000 步，--ddim_steps 可显著加速）
  python sample.py --config configs/default.yaml \
      --ckpt checkpoints/best.pth \
      --sample_idx 0 --ddim_steps 50

输出：
  out_dir/
      pred.npy        预测流场 (T_pred, 2, H, W)  已反归一化（物理量纲）
      true.npy         (如果有真值) 真实流场 (T_pred, 2, H, W)
      condition.npy    条件帧 (3, H, W)  归一化空间
      vorticity.png    预测 vs 真值 涡量对比图
      velocity_mag.png 预测 vs 真值 速度幅值对比图

本脚本使用 utils.py 的共享工具函数，与 sample_v_prediction.py 保持一致。
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from utils import (
    load_config,
    build_model,
    build_scheduler,
    load_model_from_ckpt,
    load_normalizer,
    condition_from_dataset,
    condition_from_npy,
    save_visualizations,
)


# ─────────────────────────────────────────────
#  修正版加速采样（respaced DDPM）
# ─────────────────────────────────────────────

@torch.no_grad()
def respaced_ddpm_sample(model, scheduler,
                         condition: torch.Tensor, re: torch.Tensor,
                         shape: tuple, device: str,
                         num_inference_steps: int = None) -> torch.Tensor:
    """
    正确版的（可加速的）DDPM 祖先采样（epsilon-prediction）。
    shape: (B, T, 2, H, W)
    num_inference_steps: 不填则走完整 num_steps（最准确但最慢）
    """
    num_train_steps = scheduler.num_steps
    if num_inference_steps is None or num_inference_steps >= num_train_steps:
        timesteps = list(range(num_train_steps))
    else:
        # 在 [0, num_train_steps-1] 上均匀取点，保证两端(尤其t=0)被覆盖
        raw = np.linspace(0, num_train_steps - 1, num_inference_steps)
        timesteps = sorted(set(int(round(v)) for v in raw))
    timesteps = list(reversed(timesteps))   # 从高噪声 → 低噪声

    alpha_cumprod = scheduler.register['alpha_cumprod'].to(device)  # (num_train_steps,)

    x = torch.randn(shape, device=device)
    model.eval()

    for i, t_idx in enumerate(timesteps):
        t_tensor = torch.full((shape[0],), t_idx, dtype=torch.long, device=device)
        eps_pred = model(x, t_tensor, condition, re)

        ab_t = alpha_cumprod[t_idx]
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1
        ab_prev = alpha_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

        # 由 eps_pred 反推 x0_pred（和训练时 losses.py 里的 pred_x0_from_eps 一致）
        x0_pred = (x - (1 - ab_t).sqrt() * eps_pred) / (ab_t.sqrt() + 1e-8)
        x0_pred = x0_pred.clamp(-5.0, 5.0)

        if t_prev < 0:
            # 已经到最后一步，直接用模型预测的干净流场作为最终输出
            x = x0_pred
            continue

        # ── 重新推导"等效单步"系数（respacing 核心）─────────────
        alpha_eff = ab_t / ab_prev          # 等效于跳步区间内的 alpha_t
        beta_eff  = 1.0 - alpha_eff         # 等效 beta_t

        # 标准 DDPM 后验均值 q(x_{t_prev} | x_t, x0)
        mean = (ab_prev.sqrt() * beta_eff / (1 - ab_t)) * x0_pred \
             + (alpha_eff.sqrt() * (1 - ab_prev) / (1 - ab_t)) * x

        var = beta_eff * (1 - ab_prev) / (1 - ab_t)
        x = mean + var.sqrt() * torch.randn_like(x)

    return x   # (B, T, 2, H, W)


# ─────────────────────────────────────────────
#  主流程
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='圆柱绕流 DiT 推理/采样脚本')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='训练时用的配置文件')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='模型 checkpoint 路径，例如 checkpoints/best.pth')
    parser.add_argument('--normalizer', type=str, default=None,
                        help='归一化统计量 npz 路径，默认从 ckpt 同目录下的 normalizer.npz 读取')

    # 条件来源 A：数据集采样
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='用数据集做条件时，从哪个 split 取样')
    parser.add_argument('--sample_idx', type=int, default=None,
                        help='用数据集中第几个样本做条件')

    # 条件来源 B：自定义单帧 npy
    parser.add_argument('--condition_npy', type=str, default=None,
                        help='自定义单帧 (2,H,W) 物理量纲 npy 路径')
    parser.add_argument('--re', type=float, default=None,
                        help='自定义模式下的雷诺数（物理值，例如150）')

    parser.add_argument('--ddim_steps', type=int, default=None,
                        help='加速采样步数，不填则走完整扩散步数')
    parser.add_argument('--seed', type=int, default=None,
                        help='采样随机种子')
    parser.add_argument('--out_dir', type=str, default='outputs/sample',
                        help='输出目录')
    parser.add_argument('--device', type=str, default=None,
                        help='cuda | cpu，默认读取 config 或自动检测')
    args = parser.parse_args()

    if args.sample_idx is None and args.condition_npy is None:
        parser.error("必须指定 --sample_idx（数据集模式）或 --condition_npy（自定义模式）之一")

    cfg = load_config(args.config)
    device = args.device or cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退到 CPU")
        device = 'cpu'

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    # ── 1. 模型 ──────────────────────────────────
    model = build_model(cfg, device)
    print(f"参数量: {model.count_parameters() / 1e6:.2f} M")
    model = load_model_from_ckpt(model, args.ckpt, device)

    scheduler = build_scheduler(cfg, device)

    # ── 2. 归一化器 ───────────────────────────────
    ckpt_dir = os.path.dirname(os.path.abspath(args.ckpt))
    normalizer = load_normalizer(cfg, ckpt_dir, explicit_path=args.normalizer)

    # ── 3. 条件输入 ───────────────────────────────
    if args.sample_idx is not None:
        condition, target_true, re_norm, t0 = condition_from_dataset(
            cfg, normalizer, args.split, args.sample_idx
        )
    else:
        if args.re is None:
            raise ValueError("自定义模式下必须提供 --re（物理雷诺数）")
        condition, target_true, re_norm, t0 = condition_from_npy(
            cfg, normalizer, args.condition_npy, args.re
        )

    condition = condition.to(device)
    re_norm   = re_norm.to(device)

    # ── 4. 采样 ──────────────────────────────────
    T_pred = cfg.get('T_pred', 20)
    img_size = cfg.get('img_size', 192)
    out_channels = cfg.get('out_channels', 2)
    shape = (1, T_pred, out_channels, img_size, img_size)

    print(f"开始采样 (T_pred={T_pred}, "
          f"inference_steps={args.ddim_steps or cfg.get('diff_steps', 1000)})...")
    x0_pred_norm = respaced_ddpm_sample(
        model, scheduler, condition, re_norm, shape, device,
        num_inference_steps=args.ddim_steps,
    )

    # ── 5. 反归一化到物理量纲 ─────────────────────
    pred_norm_np = x0_pred_norm[0].cpu().numpy()
    pred_phys = normalizer.inverse(pred_norm_np)

    true_phys = None
    if target_true is not None:
        true_norm_np = target_true[0].cpu().numpy()
        true_phys = normalizer.inverse(true_norm_np)

    # ── 6. 保存结果 ───────────────────────────────
    np.save(os.path.join(args.out_dir, 'pred.npy'), pred_phys)
    np.save(os.path.join(args.out_dir, 'condition.npy'), condition[0].cpu().numpy())
    print(f"[保存] 预测流场 → {os.path.join(args.out_dir, 'pred.npy')}  shape={pred_phys.shape}")

    if true_phys is not None:
        np.save(os.path.join(args.out_dir, 'true.npy'), true_phys)
        mse = float(np.mean((pred_phys - true_phys) ** 2))
        rel_l2 = float(
            np.linalg.norm(pred_phys - true_phys) / (np.linalg.norm(true_phys) + 1e-8)
        )
        print(f"[评估] 物理量纲 MSE = {mse:.6f}   相对 L2 误差 = {rel_l2:.4%}")
        with open(os.path.join(args.out_dir, 'metrics.txt'), 'w', encoding='utf-8') as f:
            f.write(f"MSE: {mse:.6f}\nRelative L2: {rel_l2:.6f}\nt0: {t0}\n")

    # ── 7. 可视化 ────────────────────────────────
    try:
        save_visualizations(pred_phys, true_phys, args.out_dir)
    except ImportError:
        print("[提示] 未安装 matplotlib，跳过可视化，仅保存了 .npy 文件")

    print(f"\n✅ 完成！全部结果保存在: {args.out_dir}")


if __name__ == '__main__':
    main()

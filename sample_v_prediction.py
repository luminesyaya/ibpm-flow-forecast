"""
推理脚本 —— v-prediction 版本（已修复后验均值 B3）
═══════════════════════════════════════════════════════════
用法示例：

  python sample_v_prediction.py --config configs/default.yaml \
      --ckpt checkpoints/best.pth \
      --sample_idx 0 --split test \
      --out_dir outputs/sample_000

v-prediction 的采样公式：
  x0_pred = √ᾱ_t · x_t − √(1-ᾱ_t) · v_pred      【减号，已验证推导】

修复内容：
  [B3] 后验均值公式：分母用 (1-ᾱ_t) 而非 √(1-ᾱ_t)；x_t 系数用 √α_eff 和 (1-ᾱ_{t-1})
  [冗余] 导入 utils.py 的共享工具函数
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
#  v-prediction 采样器（respaced DDPM，已修复后验均值）
# ─────────────────────────────────────────────

@torch.no_grad()
def respaced_ddpm_sample_v_prediction(
    model, scheduler,
    condition: torch.Tensor, re: torch.Tensor,
    shape: tuple, device: str,
    num_inference_steps: int = None
) -> torch.Tensor:
    """
    v-prediction 版本的加速采样。

    采样公式（v-prediction）：
      x0_pred = √ᾱ_t · x_t − √(1-ᾱ_t) · v_pred     ← 减号

    后验均值（标准 DDPM，已修正 B3）：
      μ = √(ᾱ_{t-1}) · β_eff / (1-ᾱ_t) · x0
        + √(α_eff) · (1-ᾱ_{t-1}) / (1-ᾱ_t) · x_t

    shape: (B, T, 2, H, W)
    num_inference_steps: 不填则走完整 num_steps
    """
    num_train_steps = scheduler.num_steps
    if num_inference_steps is None or num_inference_steps >= num_train_steps:
        timesteps = list(range(num_train_steps))
    else:
        # 均匀取点，确保包含两端 (t=0 和 t=num_train_steps-1)
        raw = np.linspace(0, num_train_steps - 1, num_inference_steps)
        timesteps = sorted(set(int(round(v)) for v in raw))
    timesteps = list(reversed(timesteps))

    alpha_cumprod = scheduler.register['alpha_cumprod'].to(device)

    x = torch.randn(shape, device=device)
    model.eval()

    for i, t_idx in enumerate(timesteps):
        t_tensor = torch.full((shape[0],), t_idx, dtype=torch.long, device=device)
        v_pred = model(x, t_tensor, condition, re)

        ab_t = alpha_cumprod[t_idx]
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1
        ab_prev = alpha_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

        # ── v-prediction 反推 x0（减号）──────────────────────
        sqrt_ab_t = ab_t.sqrt()
        sqrt_1m_ab_t = (1.0 - ab_t).sqrt()

        x0_pred = sqrt_ab_t * x - sqrt_1m_ab_t * v_pred       # ← 减号
        x0_pred = x0_pred.clamp(-5.0, 5.0)

        if t_prev < 0:
            x = x0_pred
            continue

        # ── [B3 修复] respaced 后验均值（标准 DDPM 公式）─────
        alpha_eff = ab_t / ab_prev
        beta_eff  = 1.0 - alpha_eff

        one_minus_ab_t = 1.0 - ab_t            # 不是 sqrt！
        one_minus_ab_prev = 1.0 - ab_prev      # 不是 sqrt！

        # μ = √(ᾱ_{t-1}) · β_eff / (1-ᾱ_t) · x0
        #   + √(α_eff) · (1-ᾱ_{t-1}) / (1-ᾱ_t) · x_t
        mean = (ab_prev.sqrt() * beta_eff / one_minus_ab_t) * x0_pred \
             + (alpha_eff.sqrt() * one_minus_ab_prev / one_minus_ab_t) * x

        var = beta_eff * one_minus_ab_prev / one_minus_ab_t
        x = mean + var.sqrt() * torch.randn_like(x)

    return x   # (B, T, 2, H, W)


# ─────────────────────────────────────────────
#  主函数
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='v-prediction 采样推理脚本')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--normalizer', type=str, default=None)
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--sample_idx', type=int, default=None)
    parser.add_argument('--condition_npy', type=str, default=None)
    parser.add_argument('--re', type=float, default=None)
    parser.add_argument('--num_inference_steps', type=int, default=None,
                        help='采样步数，不填则走完整1000步')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--out_dir', type=str, default='outputs/sample')
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    if args.sample_idx is None and args.condition_npy is None:
        parser.error("必须指定 --sample_idx 或 --condition_npy 之一")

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
          f"inference_steps={args.num_inference_steps or cfg.get('diff_steps', 1000)})...")
    x0_pred_norm = respaced_ddpm_sample_v_prediction(
        model, scheduler, condition, re_norm, shape, device,
        num_inference_steps=args.num_inference_steps,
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

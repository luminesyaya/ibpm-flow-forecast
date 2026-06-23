"""
排查脚本 —— v-prediction 版本（已修复 x0 反推符号 B1）
═══════════════════════════════════════════════════════════
背景：
  在高噪声区间（t>700），模型能否正确预测 v 并反推出干净流场？

修复内容：
  [B1] x0 反推公式：x0 = √ᾱ·x_t − √(1-ᾱ)·v （减号，已验证推导）

用法：
    python diagnose_denoise_v_prediction.py --config default.yaml --ckpt checkpoints/best.pth \
        --sample_idx 0 --split test --t_levels 50 100 200 500 700 800 900 999 \
        --out_dir outputs/diagnose_v_pred
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from data.dataset import (
    CylinderFlowDataset,
    FieldNormalizer,
)
from models.physics import compute_vorticity
from utils import (
    load_config,
    build_model,
    build_scheduler,
    load_model_from_ckpt,
    load_normalizer,
)


@torch.no_grad()
def single_step_denoise_test_v_pred(model, scheduler, x0_true, condition, re,
                                     t_level: int, device: str):
    """
    v-prediction 版本的单步重建测试。

    步骤：
      1. 从 x0_true 加噪得到 x_t
      2. 让模型预测 v_pred
      3. [B1 修复] 反推 x0_pred = √ᾱ·x_t − √(1-ᾱ)·v_pred   ← 减号
      4. 计算真实 v 用于对比：v_true = √ᾱ·ε − √(1-ᾱ)·x0

    返回: x0_pred, x_t, noise, v_pred, v_true
    """
    B = x0_true.shape[0]
    t_tensor = torch.full((B,), t_level, dtype=torch.long, device=device)

    # 生成噪声并加噪
    noise = torch.randn_like(x0_true)
    x_t = scheduler.add_noise(x0_true, noise, t_tensor)

    # 模型预测 v
    v_pred = model(x_t, t_tensor, condition, re)

    # ── [B1 修复] v-prediction 反推 x0：减号 ──────────────
    ab_t = scheduler.register['alpha_cumprod'][t_level].to(device)
    sqrt_ac = scheduler.register['sqrt_alpha_cumprod'][t_level].to(device)
    sqrt_1mac = scheduler.register['sqrt_one_minus_alpha_cumprod'][t_level].to(device)

    x0_pred = sqrt_ac * x_t - sqrt_1mac * v_pred    # ← 修复：减号
    x0_pred = x0_pred.clamp(-5.0, 5.0)

    # 计算真实 v：v_true = √ᾱ·ε − √(1-ᾱ)·x0_true
    v_true = sqrt_ac.view(-1, 1, 1, 1, 1) * noise \
           - sqrt_1mac.view(-1, 1, 1, 1, 1) * x0_true

    return x0_pred, x_t, noise, v_pred, v_true


def save_comparison(pred_phys, true_phys, t_level, out_dir):
    """画单步重建的对比图（取第0帧）"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    pred_t = torch.from_numpy(pred_phys).unsqueeze(0)
    true_t = torch.from_numpy(true_phys).unsqueeze(0)
    pred_vort = compute_vorticity(pred_t)[0, 0].numpy()
    true_vort = compute_vorticity(true_t)[0, 0].numpy()

    vmax = max(np.abs(pred_vort).max(), np.abs(true_vort).max()) + 1e-8

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    im0 = axes[0].imshow(pred_vort, cmap='RdBu_r', vmin=-vmax, vmax=vmax, origin='lower')
    axes[0].set_title(f'Pred x0 vorticity (t={t_level})')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(true_vort, cmap='RdBu_r', vmin=-vmax, vmax=vmax, origin='lower')
    axes[1].set_title('True x0 vorticity')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    path = os.path.join(out_dir, f'diagnose_t{t_level:04d}.png')
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description='v-prediction 单步去噪排查脚本')
    parser.add_argument('--config', type=str, default='default.yaml')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--normalizer', type=str, default=None)
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--sample_idx', type=int, default=0)
    parser.add_argument('--t_levels', type=int, nargs='+',
                        default=[50, 100, 200, 500, 700, 800, 900, 999],
                        help='要测试的噪声水平列表')
    parser.add_argument('--out_dir', type=str, default='outputs/diagnose_v_pred')
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = args.device or cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        print("[警告] CUDA 不可用，回退到 CPU")

    os.makedirs(args.out_dir, exist_ok=True)

    # ── 模型 ──────────────────────────────────────
    model = build_model(cfg, device)
    model = load_model_from_ckpt(model, args.ckpt, device)

    scheduler = build_scheduler(cfg, device)

    # ── 归一化器 ──────────────────────────────────
    ckpt_dir = os.path.dirname(os.path.abspath(args.ckpt))
    normalizer = load_normalizer(cfg, ckpt_dir, explicit_path=args.normalizer)

    # ── 取一个真实样本 ────────────────────────────
    ds = CylinderFlowDataset(
        data_root       = cfg['data_root'],
        re_list         = cfg['re_list'],
        re_range        = tuple(cfg.get('re_range', [100, 1000])),
        T_pred          = cfg.get('T_pred', 20),
        n_samples       = cfg.get('n_samples', 200),
        sdf_source      = cfg.get('sdf_source', 'analytic'),
        cylinder_params = cfg.get('cylinder_params', None),
        normalizer      = normalizer,
        split           = args.split,
        val_ratio       = cfg.get('val_ratio', 0.15),
        seed            = cfg.get('seed', 42),
        data_format     = cfg.get('data_format', 'ibpm'),
    )
    sample = ds[args.sample_idx]
    condition = sample['condition'].unsqueeze(0).to(device)
    x0_true   = sample['target'].unsqueeze(0).to(device)
    re_norm   = sample['re'].unsqueeze(0).to(device)

    print(f"[样本] split={args.split} idx={args.sample_idx} t0={sample['t0']}")
    print(f"开始在不同噪声水平下做单步重建测试: {args.t_levels}\n")

    results = []
    for t_level in args.t_levels:
        x0_pred_norm, x_t_norm, noise, v_pred, v_true = single_step_denoise_test_v_pred(
            model, scheduler, x0_true, condition, re_norm, t_level, device
        )

        # 反归一化到物理量纲
        pred_phys = normalizer.inverse(x0_pred_norm[0].cpu().numpy())
        true_phys = normalizer.inverse(x0_true[0].cpu().numpy())

        # 计算误差
        mse = float(np.mean((pred_phys - true_phys) ** 2))
        rel_l2 = float(
            np.linalg.norm(pred_phys - true_phys) / (np.linalg.norm(true_phys) + 1e-8)
        )

        # 计算 v 预测质量的额外指标
        v_pred_np = v_pred[0].cpu().numpy()
        v_true_np = v_true[0].cpu().numpy()

        # 余弦相似度
        v_pred_flat = v_pred_np.reshape(-1)
        v_true_flat = v_true_np.reshape(-1)
        cos_v = float(
            np.dot(v_pred_flat, v_true_flat) /
            (np.linalg.norm(v_pred_flat) * np.linalg.norm(v_true_flat) + 1e-8)
        )

        # 标准差
        v_std = float(v_pred_np.std())

        sqrt_ab_t = scheduler.register['sqrt_alpha_cumprod'][t_level].item()

        print(f"  t={t_level:4d} | MSE={mse:.6f} | L2={rel_l2:.2%} | "
              f"cos_v={cos_v:.3f} | v_std={v_std:.4f} | sqrt_ab_t={sqrt_ab_t:.3f}")

        fig_path = save_comparison(pred_phys, true_phys, t_level, args.out_dir)
        results.append((t_level, mse, rel_l2, cos_v, fig_path))

    print(f"\n✅ 完成，对比图保存在: {args.out_dir}/")
    print("\n── 怎么解读结果 ──")
    print("v-prediction 版本应该在高噪声区间表现更好：")
    print("  • 如果 t=800~999 的相对L2从80%+降到50%以下，说明v-prediction有效")
    print("  • 如果余弦相似度 cos_v 在高t时也能保持 > 0.9，说明v方向预测稳定")
    print("  • 如果还是不行，可能需要加数据、改架构或调整其他超参")


if __name__ == '__main__':
    main()

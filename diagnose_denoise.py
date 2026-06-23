"""
排查脚本 —— 小噪声去噪测试（diagnose whether model learned real structure）
═══════════════════════════════════════════════════════════
背景：
  训练 loss_diff 低，不代表模型真的学会了从纯噪声生成流场结构。
  扩散模型里，大 t（噪声多）时预测 eps 几乎是"抄输入"，loss 天然就低；
  小 t（噪声少）时才真正考验模型有没有学到流场结构。

  本脚本不从纯噪声开始采样，而是：
    1. 拿一个真实的 x0（测试集真值）
    2. 只加一点点噪声（对应某个较小的 t，比如 50/100/200）
    3. 让模型把这点噪声去掉，看能不能基本还原出涡街结构

  如果连这个"小噪声去噪"都做不好 → 模型本身没学到流场结构，
    问题更根本（可能是训练时长/数据量/模型容量不够）。
  如果"小噪声"能做好，但从纯噪声(t=999)开始的完整链路做不好 →
    问题更可能出在长链路采样的误差累积上，可以针对性优化采样器或
    训练策略（比如 v-prediction、更好的噪声调度等）。

用法：
    python diagnose_denoise.py --config default.yaml --ckpt checkpoints/best.pth \
        --sample_idx 0 --split test --t_levels 50 100 200 500 999 \
        --out_dir outputs/diagnose_000
"""

"""
增强版排查脚本 —— ε行为 + x0重建联合诊断
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset import CylinderFlowDataset, FieldNormalizer
from models.dit import CylinderFlowDiT, DDPMScheduler
from models.losses import compute_vorticity


def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_model(cfg, device):
    model = CylinderFlowDiT(
        img_size=cfg.get('img_size', 192),
        patch_size=cfg.get('patch_size', 8),
        cond_channels=cfg.get('cond_channels', 3),
        out_channels=cfg.get('out_channels', 2),
        embed_dim=cfg.get('embed_dim', 256),
        depth=cfg.get('depth', 4),
        n_heads=cfg.get('n_heads', 8),
        T_pred=cfg.get('T_pred', 20),
        mlp_ratio=cfg.get('mlp_ratio', 4.0),
        dropout=cfg.get('dropout', 0.1),
        diff_steps=cfg.get('diff_steps', 1000),
    ).to(device)
    return model


def load_ckpt(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


@torch.no_grad()
def single_step_denoise_test(model, scheduler, x0_true, condition, re,
                             t_level: int, device: str):
    B = x0_true.shape[0]
    t_tensor = torch.full((B,), t_level, dtype=torch.long, device=device)

    noise = torch.randn_like(x0_true)
    x_t = scheduler.add_noise(x0_true, noise, t_tensor)

    eps_pred = model(x_t, t_tensor, condition, re)

    ab_t = scheduler.register['alpha_cumprod'][t_level].to(device)

    x0_pred = (x_t - (1 - ab_t).sqrt() * eps_pred) / (ab_t.sqrt() + 1e-8)
    x0_pred = x0_pred.clamp(-5.0, 5.0)

    return x0_pred, x_t, eps_pred, noise


def save_comparison(pred_phys, true_phys, t_level, out_dir):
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
    axes[0].set_title(f'x0_pred (t={t_level})')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(true_vort, cmap='RdBu_r', vmin=-vmax, vmax=vmax, origin='lower')
    axes[1].set_title('ground truth')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    path = os.path.join(out_dir, f'diagnose_t{t_level:04d}.png')
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='default.yaml')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--sample_idx', type=int, default=0)
    parser.add_argument('--t_levels', type=int, nargs='+',
                        default=[50, 100, 200, 500, 999])
    parser.add_argument('--out_dir', type=str, default='outputs/diagnose')
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs(args.out_dir, exist_ok=True)

    # model
    model = build_model(cfg, device)
    model = load_ckpt(model, args.ckpt, device)

    scheduler = DDPMScheduler(
        num_steps=cfg.get('diff_steps', 1000),
        beta_start=cfg.get('beta_start', 1e-4),
        beta_end=cfg.get('beta_end', 0.02),
        device=device,
    )

    # normalizer
    ckpt_dir = os.path.dirname(os.path.abspath(args.ckpt))
    norm_path = os.path.join(ckpt_dir, 'normalizer.npz')
    normalizer = FieldNormalizer().load(norm_path)

    # dataset
    ds = CylinderFlowDataset(
        data_root=cfg['data_root'],
        re_list=cfg['re_list'],
        re_range=tuple(cfg.get('re_range', [100, 1000])),
        T_pred=cfg.get('T_pred', 20),
        n_samples=cfg.get('n_samples', 200),
        sdf_source=cfg.get('sdf_source', 'analytic'),
        cylinder_params=cfg.get('cylinder_params', None),
        normalizer=normalizer,
        split=args.split,
        val_ratio=cfg.get('val_ratio', 0.15),
        seed=cfg.get('seed', 42),
        data_format=cfg.get('data_format', 'ibpm'),
    )

    sample = ds[args.sample_idx]
    condition = sample['condition'].unsqueeze(0).to(device)
    x0_true = sample['target'].unsqueeze(0).to(device)
    re = sample['re'].unsqueeze(0).to(device)

    print(f"[sample] idx={args.sample_idx}")

    for t_level in args.t_levels:

        x0_pred, x_t, eps_pred, noise = single_step_denoise_test(
            model, scheduler, x0_true, condition, re, t_level, device
        )

        # ===== metrics =====

        pred_phys = normalizer.inverse(x0_pred[0].cpu().numpy())
        true_phys = normalizer.inverse(x0_true[0].cpu().numpy())

        mse = np.mean((pred_phys - true_phys) ** 2)
        rel_l2 = np.linalg.norm(pred_phys - true_phys) / (np.linalg.norm(true_phys) + 1e-8)

        # ===== ε diagnostics =====
        eps_flat = eps_pred.flatten()
        noise_flat = noise.flatten()
        x_t_flat = x_t.flatten()

        cos_eps = F.cosine_similarity(
            eps_flat.unsqueeze(0),
            noise_flat.unsqueeze(0),
            dim=1
        ).item()

        eps_std = eps_pred.std().item()

        corr = np.corrcoef(
            eps_flat.cpu().numpy(),
            x_t_flat.cpu().numpy()
        )[0, 1]

        ab_t = scheduler.register['alpha_cumprod'][t_level].item()

        print(
            f"t={t_level:4d} | "
            f"MSE={mse:.6f} | L2={rel_l2:.2%} | "
            f"cos_eps={cos_eps:.3f} | eps_std={eps_std:.4f} | corr={corr:.3f} | "
            f"sigma_sqrt={ab_t**0.5:.3f}"
        )

        save_comparison(pred_phys, true_phys, t_level, args.out_dir)

    print(f"\nDone → {args.out_dir}")


if __name__ == '__main__':
    main()
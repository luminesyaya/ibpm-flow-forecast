"""
评估与可视化
生成论文所需的定量指标与定性图表：
  - RMSE / Relative L2 曲线（逐帧）
  - 涡量场对比图（pred vs gt vs error）
  - 动能谱对比图
  - Re 泛化能力热力图

用法:
    python evaluate.py --config configs/default.yaml \
                       --ckpt checkpoints/best.pth \
                       --output results/
"""

import os
import sys
import argparse
import json
import yaml
import numpy as np
from pathlib import Path

import torch
from torch.cuda.amp import autocast

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import CenteredNorm

sys.path.insert(0, str(Path(__file__).parent))
from data.dataset  import build_dataloaders, FieldNormalizer
from models.dit    import CylinderFlowDiT, DDPMScheduler
from models.physics import compute_vorticity, compute_energy_spectrum  # ← 修复 B4
from utils import build_model, build_scheduler, load_model_from_ckpt   # ← 使用共享工具


# ─────────────────────────────────────────────
#  指标计算
# ─────────────────────────────────────────────

def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    pred, target: (B, T, 2, H, W)
    返回逐样本均值
    """
    err  = ((pred - target)**2).sum(dim=(-4, -3, -2, -1)).sqrt()
    norm = (target**2).sum(dim=(-4, -3, -2, -1)).sqrt() + 1e-8
    return (err / norm).mean().item()


def rmse_per_frame(pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """返回 (T,) 逐帧 RMSE"""
    diff = (pred - target)**2
    return diff.mean(dim=(0, 2, 3, 4)).sqrt().cpu().numpy()


# ─────────────────────────────────────────────
#  采样（推理）
# ─────────────────────────────────────────────

@torch.no_grad()
def sample_predictions(model, diff_scheduler, loader, device, cfg,
                       n_samples: int = 4, ddim_steps: int = 50):
    """
    从测试集中取 n_samples 个样本，运行扩散采样生成预测
    返回: preds, targets, conditions (均为 CPU tensor)
    """
    model.eval()
    preds, targets, conditions = [], [], []
    total_collected = 0

    for batch in loader:
        if total_collected >= n_samples:
            break
        condition = batch['condition'].to(device)   # (B, 3, H, W)
        target    = batch['target'].to(device)      # (B, T, 2, H, W)
        re        = batch['re'].to(device)

        B, T, C, H, W = target.shape
        shape = (B, T, C, H, W)

        pred = diff_scheduler.sample(
            model, condition, re, shape, device, ddim_steps=ddim_steps
        )

        preds.append(pred.cpu())
        targets.append(target.cpu())
        conditions.append(condition.cpu())
        total_collected += B

    # ── 修复 B6：先 cat 再切片，而非切片列表 ────────────────
    all_preds    = torch.cat(preds)[:n_samples]
    all_targets  = torch.cat(targets)[:n_samples]
    all_conds    = torch.cat(conditions)[:n_samples]

    return all_preds, all_targets, all_conds


# ─────────────────────────────────────────────
#  绘图函数
# ─────────────────────────────────────────────

def plot_vorticity_comparison(pred, target, sample_idx: int,
                               frame_indices: list, save_path: str):
    """
    绘制涡量场：Ground Truth | Prediction | Error
    pred, target: (B, T, 2, H, W)
    """
    n_frames = len(frame_indices)
    fig, axes = plt.subplots(3, n_frames,
                             figsize=(4 * n_frames, 9),
                             constrained_layout=True)
    fig.suptitle(f'Vorticity Comparison (Sample {sample_idx})',
                 fontsize=14, fontweight='bold')

    for col, t_idx in enumerate(frame_indices):
        uv_pred   = pred[sample_idx, t_idx].unsqueeze(0)    # (1, 2, H, W)
        uv_target = target[sample_idx, t_idx].unsqueeze(0)

        vort_pred   = compute_vorticity(uv_pred).squeeze().numpy()
        vort_target = compute_vorticity(uv_target).squeeze().numpy()
        vort_err    = np.abs(vort_pred - vort_target)

        vmax = max(np.abs(vort_target).max(), 1e-8)
        norm = CenteredNorm(vcenter=0, halfrange=vmax)
        cmap_div  = 'RdBu_r'
        cmap_err  = 'hot_r'

        # Row 0: Ground Truth
        im0 = axes[0, col].imshow(vort_target, cmap=cmap_div, norm=norm,
                                   origin='lower', aspect='equal')
        axes[0, col].set_title(f't={t_idx+1}', fontsize=10)
        axes[0, col].axis('off')
        if col == 0:
            axes[0, col].set_ylabel('Ground Truth', fontsize=10)
            plt.colorbar(im0, ax=axes[0, col], fraction=0.046, pad=0.04)

        # Row 1: Prediction
        im1 = axes[1, col].imshow(vort_pred, cmap=cmap_div, norm=norm,
                                   origin='lower', aspect='equal')
        axes[1, col].axis('off')
        if col == 0:
            axes[1, col].set_ylabel('Prediction', fontsize=10)
            plt.colorbar(im1, ax=axes[1, col], fraction=0.046, pad=0.04)

        # Row 2: Absolute Error
        im2 = axes[2, col].imshow(vort_err, cmap=cmap_err,
                                   origin='lower', aspect='equal')
        axes[2, col].axis('off')
        if col == 0:
            axes[2, col].set_ylabel('Abs. Error', fontsize=10)
            plt.colorbar(im2, ax=axes[2, col], fraction=0.046, pad=0.04)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存涡量对比图: {save_path}")


def plot_rmse_curve(pred, target, save_path: str, label: str = 'DiT'):
    """逐帧 RMSE 曲线"""
    rmse = rmse_per_frame(pred, target)   # (T,)
    T = len(rmse)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, T+1), rmse, 'b-o', markersize=4, label=label)
    ax.set_xlabel('Prediction Frame', fontsize=12)
    ax.set_ylabel('RMSE', fontsize=12)
    ax.set_title('Frame-wise RMSE', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  保存RMSE曲线: {save_path}")


def plot_energy_spectrum(pred, target, sample_idx: int,
                          frame_idx: int, save_path: str,
                          n_bins: int = 32):
    """动能谱对比"""
    p = pred[sample_idx:sample_idx+1, frame_idx:frame_idx+1]    # (1,1,2,H,W)
    t = target[sample_idx:sample_idx+1, frame_idx:frame_idx+1]

    spec_p = compute_energy_spectrum(p, n_bins).squeeze().numpy()
    spec_t = compute_energy_spectrum(t, n_bins).squeeze().numpy()

    k_bins = np.arange(1, n_bins+1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(k_bins, spec_t + 1e-12, 'k-',  linewidth=2, label='Ground Truth')
    ax.loglog(k_bins, spec_p + 1e-12, 'r--', linewidth=2, label='Prediction')

    # Kolmogorov -5/3 参考线
    k_ref  = k_bins[2:15]
    e_ref  = spec_t[2] * (k_ref / k_ref[0])**(-5/3)
    ax.loglog(k_ref, e_ref, 'b:', linewidth=1.5, label=r'$k^{-5/3}$ ref')

    ax.set_xlabel('Wavenumber $k$', fontsize=12)
    ax.set_ylabel('Energy $E(k)$', fontsize=12)
    ax.set_title(f'Kinetic Energy Spectrum (frame {frame_idx+1})', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  保存能谱图: {save_path}")


def print_metrics(pred, target):
    """打印汇总指标"""
    rel_l2 = relative_l2(pred, target)
    rmse   = rmse_per_frame(pred, target)

    # 对 pred/target reshape 为 (B*T, 2, H, W) 以便 compute_vorticity
    B, T, C, H, W = pred.shape
    vort_pred   = compute_vorticity(pred.reshape(-1, C, H, W))
    vort_target = compute_vorticity(target.reshape(-1, C, H, W))
    vort_rmse   = ((vort_pred - vort_target)**2).mean().sqrt().item()

    print("\n" + "="*50)
    print("  评估指标汇总")
    print("="*50)
    print(f"  Relative L2 Error : {rel_l2:.4f}")
    print(f"  Mean RMSE         : {rmse.mean():.4f}  (帧 {rmse.argmax()+1} 最差: {rmse.max():.4f})")
    print(f"  Vorticity RMSE    : {vort_rmse:.4f}")
    print("="*50 + "\n")

    return {'rel_l2': rel_l2, 'mean_rmse': float(rmse.mean()), 'vort_rmse': vort_rmse}


# ─────────────────────────────────────────────
#  主评估函数
# ─────────────────────────────────────────────

def main(cfg: dict, ckpt_path: str, output_dir: str, ddim_steps: int):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

    # ── 数据 ──────────────────────────────────
    print("加载数据...")
    _, _, test_loader, _ = build_dataloaders(cfg)

    # ── 模型 ──────────────────────────────────
    print(f"加载模型: {ckpt_path}")
    model = build_model(cfg, device)           # ← 使用共享 build_model
    model = load_model_from_ckpt(model, ckpt_path, device)
    print(f"  参数量: {model.count_parameters()/1e6:.2f} M")

    diff_scheduler = build_scheduler(cfg, device)  # ← 使用共享 build_scheduler

    # ── 采样 ──────────────────────────────────
    print(f"生成预测（DDIM {ddim_steps} 步）...")
    n_eval = cfg.get('n_eval_samples', 16)
    preds, targets, conditions = sample_predictions(
        model, diff_scheduler, test_loader, device, cfg,
        n_samples=n_eval, ddim_steps=ddim_steps
    )

    # ── 指标 ──────────────────────────────────
    metrics = print_metrics(preds, targets)

    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # ── 图表 ──────────────────────────────────
    print("生成可视化图表...")

    # 涡量对比（取第0个样本，展示第1/5/10/15/20帧）
    T_pred = preds.shape[1]
    frame_indices = [0, min(4, T_pred-1), min(9, T_pred-1),
                     min(14, T_pred-1), T_pred-1]
    frame_indices = sorted(set(frame_indices))  # 去重排序

    plot_vorticity_comparison(
        preds, targets, sample_idx=0,
        frame_indices=frame_indices,
        save_path=os.path.join(output_dir, 'vorticity_comparison.png')
    )

    # RMSE 曲线
    plot_rmse_curve(preds, targets,
                    save_path=os.path.join(output_dir, 'rmse_curve.png'))

    # 能谱（第0样本，中间帧）
    mid_frame = min(9, T_pred - 1)
    plot_energy_spectrum(
        preds, targets, sample_idx=0, frame_idx=mid_frame,
        save_path=os.path.join(output_dir, 'energy_spectrum.png')
    )

    print(f"\n全部结果已保存至: {output_dir}")


# ─────────────────────────────────────────────
#  入口
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',     type=str, required=True)
    parser.add_argument('--ckpt',       type=str, required=True)
    parser.add_argument('--output',     type=str, default='results/')
    parser.add_argument('--ddim_steps', type=int, default=50)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg, args.ckpt, args.output, args.ddim_steps)

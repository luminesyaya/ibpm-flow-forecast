"""
共享工具函数
═══════════════════════════════════════════════════════════
train / sample / evaluate / diagnose 等脚本共用的函数，
避免代码重复，统一维护。

包含：
  - 配置加载 (load_config)
  - 模型构造 (build_model)
  - Checkpoint 加载 (load_model_from_ckpt)
  - 归一化器加载 (load_normalizer)
  - 条件输入构造 (condition_from_dataset, condition_from_npy)
  - 可视化 (save_visualizations)
  - 调度器构造 (build_scheduler)
"""

import os
import numpy as np
import torch

from data.dataset import (
    CylinderFlowDataset,
    FieldNormalizer,
    sdf_from_cylinder,
)
from models.dit import CylinderFlowDiT, DDPMScheduler
from models.physics import compute_vorticity


# ─────────────────────────────────────────────
#  配置加载
# ─────────────────────────────────────────────

def load_config(path: str) -> dict:
    """加载 YAML 配置文件"""
    import yaml
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────
#  模型构造（统一参数，与训练时保持一致）
# ─────────────────────────────────────────────

def build_model(cfg: dict, device: str) -> CylinderFlowDiT:
    """根据配置字典构造 CylinderFlowDiT 模型"""
    model = CylinderFlowDiT(
        img_size      = cfg.get('img_size', 192),
        patch_size    = cfg.get('patch_size', 8),
        cond_channels = cfg.get('cond_channels', 3),
        out_channels  = cfg.get('out_channels', 2),
        embed_dim     = cfg.get('embed_dim', 256),
        depth         = cfg.get('depth', 4),
        n_heads       = cfg.get('n_heads', 8),
        T_pred        = cfg.get('T_pred', 20),
        mlp_ratio     = cfg.get('mlp_ratio', 4.0),
        dropout       = cfg.get('dropout', 0.1),
        diff_steps    = cfg.get('diff_steps', 1000),
    ).to(device)
    return model


# ─────────────────────────────────────────────
#  调度器构造
# ─────────────────────────────────────────────

def build_scheduler(cfg: dict, device: str) -> DDPMScheduler:
    """根据配置字典构造 DDPMScheduler"""
    return DDPMScheduler(
        num_steps  = cfg.get('diff_steps', 1000),
        beta_start = cfg.get('beta_start', 1e-4),
        beta_end   = cfg.get('beta_end', 0.02),
        device     = device,
    )


# ─────────────────────────────────────────────
#  Checkpoint 加载
# ─────────────────────────────────────────────

def load_model_from_ckpt(model: torch.nn.Module, ckpt_path: str, device: str):
    """
    兼容两种 checkpoint 格式：
      1) train.py save_checkpoint 存的 dict：{'model': state_dict, ...}
      2) 直接存的纯 state_dict
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
        epoch = ckpt.get('epoch', None)
        best_val_loss = ckpt.get('best_val_loss', None)
        print(f"[Checkpoint] 已加载 '{ckpt_path}' "
              f"(epoch={epoch}, best_val_loss={best_val_loss})")
    else:
        state_dict = ckpt
        print(f"[Checkpoint] 已加载纯 state_dict '{ckpt_path}'")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  [警告] 缺失的参数键: {missing}")
    if unexpected:
        print(f"  [警告] 多余的参数键: {unexpected}")
    model.eval()
    return model


# ─────────────────────────────────────────────
#  归一化器加载
# ─────────────────────────────────────────────

def load_normalizer(cfg: dict, ckpt_dir: str, explicit_path: str = None) -> FieldNormalizer:
    """
    加载归一化器。
    优先使用 explicit_path（如 --normalizer 参数），
    否则从 ckpt_dir 下找 normalizer.npz。
    """
    if explicit_path:
        normalizer = FieldNormalizer().load(explicit_path)
        print(f"[Normalizer] 已加载 '{explicit_path}'")
        return normalizer

    norm_path = os.path.join(ckpt_dir, 'normalizer.npz')
    if not os.path.exists(norm_path):
        raise FileNotFoundError(
            f"找不到归一化统计量文件: {norm_path}\n"
            f"训练脚本 train.py 会在 ckpt_dir 下自动保存 normalizer.npz，"
            f"请确认该文件和 checkpoint 在同一目录，或用 --normalizer 显式指定路径。"
        )
    normalizer = FieldNormalizer().load(norm_path)
    print(f"[Normalizer] 已加载 '{norm_path}'  "
          f"mean={normalizer.mean.squeeze()}, std={normalizer.std.squeeze()}")
    return normalizer


# ─────────────────────────────────────────────
#  条件输入构造（数据集模式）
# ─────────────────────────────────────────────

def condition_from_dataset(cfg: dict, normalizer: FieldNormalizer,
                           split: str, sample_idx: int):
    """
    从数据集里取一个真实样本作为条件，同时返回真值 target 用于对比评估。

    返回:
      condition   (1, 3, H, W) tensor (已归一化)
      target_true (1, T, 2, H, W) tensor (已归一化)
      re_norm     (1,) tensor
      t0          int
    """
    ds = CylinderFlowDataset(
        data_root       = cfg['data_root'],
        re_list         = cfg['re_list'],
        re_range        = tuple(cfg.get('re_range', [100, 1000])),
        T_pred          = cfg.get('T_pred', 20),
        n_samples       = cfg.get('n_samples', 200),
        sdf_source      = cfg.get('sdf_source', 'analytic'),
        cylinder_params = cfg.get('cylinder_params', None),
        normalizer      = normalizer,
        split           = split,
        val_ratio       = cfg.get('val_ratio', 0.15),
        seed            = cfg.get('seed', 42),
        data_format     = cfg.get('data_format', 'ibpm'),
    )
    if sample_idx >= len(ds):
        raise IndexError(
            f"--sample_idx={sample_idx} 超出范围，"
            f"split='{split}' 共有 {len(ds)} 个样本（有效范围 0~{len(ds)-1}）"
        )
    sample = ds[sample_idx]
    condition   = sample['condition'].unsqueeze(0)    # (1, 3, H, W)
    target_true = sample['target'].unsqueeze(0)       # (1, T, 2, H, W)
    re_norm     = sample['re'].unsqueeze(0)            # (1,)
    t0          = sample['t0']
    print(f"[Dataset] split='{split}' idx={sample_idx} "
          f"起始帧 t0={t0}  Re_norm={re_norm.item():.4f}")
    return condition, target_true, re_norm, t0


# ─────────────────────────────────────────────
#  条件输入构造（自定义 npy 模式）
# ─────────────────────────────────────────────

def condition_from_npy(cfg: dict, normalizer: FieldNormalizer,
                       npy_path: str, re_value: float):
    """
    从用户指定的单帧 (2, H, W) 原始物理量纲 npy 构造条件输入。
    自动用 cfg 里的 cylinder_params 算 SDF，并用 re_range 归一化 Re。

    返回:
      condition   (1, 3, H, W) tensor
      target_true  None
      re_norm     (1,) tensor
      t0           None
    """
    raw = np.load(npy_path).astype(np.float32)
    assert raw.ndim == 3 and raw.shape[0] == 2, \
        f"期望 (2, H, W)，实际 {raw.shape}"
    H, W = raw.shape[1], raw.shape[2]

    cyl = cfg.get('cylinder_params', None)
    if cyl is None:
        raise ValueError("cfg 中缺少 cylinder_params，无法生成解析 SDF")
    sdf = sdf_from_cylinder(H, W, **cyl)
    sdf_norm = sdf / (np.abs(sdf).max() + 1e-8)

    U0_norm = normalizer.transform(raw[np.newaxis])[0]   # (2, H, W) 归一化

    condition = np.concatenate([U0_norm, sdf_norm[np.newaxis]], axis=0)   # (3, H, W)
    condition = torch.from_numpy(condition).unsqueeze(0).float()          # (1, 3, H, W)

    re_range = tuple(cfg.get('re_range', [100, 1000]))
    re_norm  = (re_value - re_range[0]) / (re_range[1] - re_range[0])
    re_norm  = torch.tensor([re_norm], dtype=torch.float32)

    print(f"[自定义条件] 从 '{npy_path}' 构造，Re={re_value} → Re_norm={re_norm.item():.4f}")
    return condition, None, re_norm, None


# ─────────────────────────────────────────────
#  可视化
# ─────────────────────────────────────────────

def save_visualizations(pred_phys: np.ndarray, true_phys, out_dir: str):
    """
    pred_phys: (T, 2, H, W) 物理量纲
    true_phys: (T, 2, H, W) 或 None
    画涡量和速度幅值的对比图（取 t=0, T//2, T-1 三帧）
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    T = pred_phys.shape[0]
    frame_idxs = sorted(set([0, T // 2, T - 1]))

    pred_t = torch.from_numpy(pred_phys).unsqueeze(0)   # (1, T, 2, H, W)
    pred_vort = compute_vorticity(pred_t)[0].numpy()    # (T, H, W)

    has_true = true_phys is not None
    if has_true:
        true_t = torch.from_numpy(true_phys).unsqueeze(0)
        true_vort = compute_vorticity(true_t)[0].numpy()

    # ── 涡量图 ──────────────────────────────────
    n_rows = 2 if has_true else 1
    fig, axes = plt.subplots(n_rows, len(frame_idxs),
                             figsize=(4 * len(frame_idxs), 4 * n_rows),
                             squeeze=False)
    vmax = np.abs(pred_vort[frame_idxs]).max()
    if has_true:
        vmax = max(vmax, np.abs(true_vort[frame_idxs]).max())
    vmax = vmax + 1e-8

    for j, fi in enumerate(frame_idxs):
        ax = axes[0][j]
        im = ax.imshow(pred_vort[fi], cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                       origin='lower')
        ax.set_title(f'Pred vorticity, t={fi}')
        plt.colorbar(im, ax=ax, fraction=0.046)
        if has_true:
            ax2 = axes[1][j]
            im2 = ax2.imshow(true_vort[fi], cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                             origin='lower')
            ax2.set_title(f'True vorticity, t={fi}')
            plt.colorbar(im2, ax=ax2, fraction=0.046)

    plt.tight_layout()
    vort_path = os.path.join(out_dir, 'vorticity.png')
    plt.savefig(vort_path, dpi=150)
    plt.close(fig)
    print(f"[可视化] 涡量对比图 → {vort_path}")

    # ── 速度幅值图 ──────────────────────────────
    pred_mag = np.sqrt(pred_phys[:, 0] ** 2 + pred_phys[:, 1] ** 2)   # (T, H, W)
    if has_true:
        true_mag = np.sqrt(true_phys[:, 0] ** 2 + true_phys[:, 1] ** 2)

    fig, axes = plt.subplots(n_rows, len(frame_idxs),
                             figsize=(4 * len(frame_idxs), 4 * n_rows),
                             squeeze=False)
    vmax2 = pred_mag[frame_idxs].max()
    if has_true:
        vmax2 = max(vmax2, true_mag[frame_idxs].max())

    for j, fi in enumerate(frame_idxs):
        ax = axes[0][j]
        im = ax.imshow(pred_mag[fi], cmap='viridis', vmin=0, vmax=vmax2,
                       origin='lower')
        ax.set_title(f'Pred |U|, t={fi}')
        plt.colorbar(im, ax=ax, fraction=0.046)
        if has_true:
            ax2 = axes[1][j]
            im2 = ax2.imshow(true_mag[fi], cmap='viridis', vmin=0, vmax=vmax2,
                             origin='lower')
            ax2.set_title(f'True |U|, t={fi}')
            plt.colorbar(im2, ax=ax2, fraction=0.046)

    plt.tight_layout()
    mag_path = os.path.join(out_dir, 'velocity_mag.png')
    plt.savefig(mag_path, dpi=150)
    plt.close(fig)
    print(f"[可视化] 速度幅值对比图 → {mag_path}")

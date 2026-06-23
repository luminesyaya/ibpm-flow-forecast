"""
物理计算工具 —— 涡量、能量谱等
═══════════════════════════════════════════════════════════
所有 loss 和评估模块共用此处的实现，避免代码重复。
"""

import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────
#  涡量计算（中心差分，纯 tensor 向量化）
# ─────────────────────────────────────────────

def compute_vorticity(uv: torch.Tensor) -> torch.Tensor:
    """
    ω = ∂V/∂x - ∂U/∂y

    uv: (..., 2, H, W)   channel 0=U, 1=V
    返回: (..., H, W)

    边界用 replicate padding 补全，完全向量化，无 Python 层索引循环。
    """
    U = uv[..., 0, :, :]   # (..., H, W)
    V = uv[..., 1, :, :]

    # ∂V/∂x — 沿 W 方向，用 replicate padding 处理边界
    V_padded = F.pad(V, (1, 1, 0, 0), mode='replicate')       # (..., H, W+2)
    dVdx = (V_padded[..., 2:] - V_padded[..., :-2]) / 2.0    # (..., H, W)

    # ∂U/∂y — 沿 H 方向
    U_padded = F.pad(U, (0, 0, 1, 1), mode='replicate')       # (..., H+2, W)
    dUdy = (U_padded[..., 2:, :] - U_padded[..., :-2, :]) / 2.0  # (..., H, W)

    return dVdx - dUdy


# ─────────────────────────────────────────────
#  动能谱计算
# ─────────────────────────────────────────────

def compute_energy_spectrum(uv: torch.Tensor, n_bins: int = 32) -> torch.Tensor:
    """
    2D 动能谱 E(k)，按径向波数分箱。

    uv: (..., 2, H, W)
    返回: (..., n_bins)
    """
    *batch_dims, C, H, W = uv.shape

    U = uv[..., 0, :, :]
    V = uv[..., 1, :, :]

    # 2D FFT
    U_hat = torch.fft.fft2(U)
    V_hat = torch.fft.fft2(V)

    # 动能谱密度
    E_k = 0.5 * (U_hat.abs() ** 2 + V_hat.abs() ** 2)   # (..., H, W)

    # 径向波数
    ky = torch.fft.fftfreq(H, device=uv.device).abs()
    kx = torch.fft.fftfreq(W, device=uv.device).abs()
    KY, KX = torch.meshgrid(ky, kx, indexing='ij')
    K = torch.sqrt(KX ** 2 + KY ** 2)                    # (H, W)

    # 分箱
    k_max = K.max()
    bin_edges = torch.linspace(0, k_max, n_bins + 1, device=uv.device)
    spec = torch.zeros(*batch_dims, n_bins, device=uv.device)

    for i in range(n_bins):
        mask = (K >= bin_edges[i]) & (K < bin_edges[i + 1])
        count = mask.sum()
        if count > 0:
            # 对 batch 维度求和后取均值
            spec[..., i] = E_k[..., mask].mean(dim=-1)

    return spec


# ─────────────────────────────────────────────
#  散度计算（辅助，暂未加入 loss）
# ─────────────────────────────────────────────

def compute_divergence(uv: torch.Tensor) -> torch.Tensor:
    """
    ∇·u = ∂U/∂x + ∂V/∂y

    uv: (..., 2, H, W)
    返回: (..., H, W)
    """
    U = uv[..., 0, :, :]
    V = uv[..., 1, :, :]

    U_padded = F.pad(U, (1, 1, 0, 0), mode='replicate')
    dUdx = (U_padded[..., 2:] - U_padded[..., :-2]) / 2.0

    V_padded = F.pad(V, (0, 0, 1, 1), mode='replicate')
    dVdy = (V_padded[..., 2:, :] - V_padded[..., :-2, :]) / 2.0

    return dUdx + dVdy

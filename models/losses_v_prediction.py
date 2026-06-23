"""
物理感知损失函数 —— v-prediction 版本
═══════════════════════════════════════════════════════════
两项构成：
  1. Diffusion Loss (MSE on v)      — 扩散模型主任务，预测速度项 v 而不是噪声 ε
  2. Vorticity Loss (MSE on x0)     — 涡量结构约束，作用在还原的流场上

为什么改成 v-prediction：
  - 在高噪声水平(t接近999)，预测 ε 的信噪比太低，模型很难学
  - v 的信噪比在全噪声范围上更均衡，高 t 也能学得更好
  - 反推 x0 的公式：x0 = √ᾱ·x_t − √(1-ᾱ)·v_pred  【已修正符号】

推导：
  扩散过程：x_t = √ᾱ·x0 + √(1-ᾱ)·ε
  定义 v = √ᾱ·ε − √(1-ᾱ)·x0（速度项）
  反推 x0：
    v = √ᾱ·ε − √(1-ᾱ)·x0
    √(1-ᾱ)·ε = x_t − √ᾱ·x0
    ε = (x_t − √ᾱ·x0) / √(1-ᾱ)
    v = √ᾱ·(x_t − √ᾱ·x0)/√(1-ᾱ) − √(1-ᾱ)·x0
      = √ᾱ/√(1-ᾱ)·x_t − ᾱ/√(1-ᾱ)·x0 − (1-ᾱ)/√(1-ᾱ)·x0
      = √ᾱ/√(1-ᾱ)·x_t − 1/√(1-ᾱ)·x0
    √(1-ᾱ)·v = √ᾱ·x_t − x0
    x0 = √ᾱ·x_t − √(1-ᾱ)·v     ← 注意是减号！

涡量计算统一从 models.physics 导入，与 epsilon-prediction 版本共用同一实现。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.physics import compute_vorticity


# ─────────────────────────────────────────────
#  x0 反推（从 v 预测还原干净流场）【已修正符号】
# ─────────────────────────────────────────────

def pred_x0_from_v(x_t: torch.Tensor, v_pred: torch.Tensor,
                   sqrt_alpha_cumprod: torch.Tensor,
                   sqrt_one_minus_alpha_cumprod: torch.Tensor,
                   t: torch.Tensor) -> torch.Tensor:
    """
    由预测速度项 v_pred 反推干净流场 x0_pred：
        x0_pred = √ᾱ_t · x_t − √(1-ᾱ_t) · v_pred    【减号！已验证数学推导】

    x_t, v_pred: (B, T, 2, H, W)
    t:           (B,)
    sqrt_*:      调度器里的预计算张量，shape (num_steps,)
    """
    s_a = sqrt_alpha_cumprod[t].view(-1, 1, 1, 1, 1)           # (B,1,1,1,1)  √ᾱ
    s_b = sqrt_one_minus_alpha_cumprod[t].view(-1, 1, 1, 1, 1) # (B,1,1,1,1)  √(1-ᾱ)

    x0_pred = s_a * x_t - s_b * v_pred   # ← 修正：减号

    # 截断到合理范围，防止极端时间步时数值爆炸
    x0_pred = x0_pred.clamp(-5.0, 5.0)
    return x0_pred


# ─────────────────────────────────────────────
#  组合 Loss
# ─────────────────────────────────────────────

class PhysicsAwareLoss(nn.Module):
    """
    总损失 = L_diff + λ_vort * L_vort

    L_diff: MSE(v_pred, v_true)                   v 预测主任务（比 ε 更稳定）
    L_vort: MSE(ω(x0_pred), ω(x0_true))           涡量结构约束

    参数：
        lambda_vort: 涡量 loss 权重，建议从 0.1 开始
    """
    def __init__(self, lambda_vort: float = 0.1):
        super().__init__()
        self.lambda_vort = lambda_vort

    def forward(
        self,
        v_pred:                      torch.Tensor,   # (B, T, 2, H, W) 预测 v
        v_true:                      torch.Tensor,   # (B, T, 2, H, W) 真实 v
        x_t:                         torch.Tensor,   # (B, T, 2, H, W) 加噪流场
        x0_true:                     torch.Tensor,   # (B, T, 2, H, W) 干净流场
        t:                           torch.Tensor,   # (B,)             时间步
        sqrt_alpha_cumprod:          torch.Tensor,   # (num_steps,)
        sqrt_one_minus_alpha_cumprod: torch.Tensor,  # (num_steps,)
    ):
        # ── 1. 扩散主 loss（v 预测空间）────────────────────────
        l_diff = F.mse_loss(v_pred, v_true)

        # ── 2. 反推 x0_pred（流场空间）──────────────────────
        x0_pred = pred_x0_from_v(
            x_t, v_pred,
            sqrt_alpha_cumprod, sqrt_one_minus_alpha_cumprod, t
        )

        # ── 3. 涡量 loss（对 x0 施加物理约束）───────────────
        vort_pred = compute_vorticity(x0_pred)
        vort_true = compute_vorticity(x0_true)
        l_vort    = F.mse_loss(vort_pred, vort_true)

        # ── 4. 加权求和 ──────────────────────────────────────
        # v-prediction 的信噪比在全噪声范围更均衡，
        # 不需要像 epsilon 版本那样按 √ᾱ_t 降权
        total = l_diff + self.lambda_vort * l_vort

        return total, {
            'loss_total': total.item(),
            'loss_diff':  l_diff.item(),
            'loss_vort':  l_vort.item(),
        }

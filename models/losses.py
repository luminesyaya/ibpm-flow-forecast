"""
物理感知损失函数 —— epsilon-prediction 版本
═══════════════════════════════════════════════════════════
两项构成：
  1. Diffusion Loss (MSE on noise)   — 扩散模型主任务，作用在噪声空间
  2. Vorticity Loss (MSE on x0)      — 涡量结构约束，作用在还原的流场上

为什么这样设计：
  - 扩散模型训练预测噪声 ε，物理意义在流场 x0 上
  - 从 ε_pred 反推 x0_pred = (x_t - √(1-ᾱ) · ε_pred) / √ᾱ
  - 再对 x0_pred 施加涡量约束，两项各司其职

涡量计算统一从 models.physics 导入，与 v-prediction 版本共用同一实现。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.physics import compute_vorticity


# ─────────────────────────────────────────────
#  x0 反推（从噪声预测还原干净流场）
# ─────────────────────────────────────────────

def pred_x0_from_eps(x_t: torch.Tensor, eps_pred: torch.Tensor,
                     sqrt_alpha_cumprod: torch.Tensor,
                     sqrt_one_minus_alpha_cumprod: torch.Tensor,
                     t: torch.Tensor) -> torch.Tensor:
    """
    由预测噪声 ε_pred 反推干净流场 x0_pred：
        x0_pred = (x_t - √(1-ᾱ_t) · ε_pred) / √ᾱ_t

    x_t, eps_pred: (B, T, 2, H, W)
    t:             (B,)
    sqrt_*:        调度器里的预计算张量，shape (num_steps,)
    """
    s_a = sqrt_alpha_cumprod[t].view(-1, 1, 1, 1, 1)           # (B,1,1,1,1)
    s_b = sqrt_one_minus_alpha_cumprod[t].view(-1, 1, 1, 1, 1)

    x0_pred = (x_t - s_b * eps_pred) / (s_a + 1e-8)

    # 截断到合理范围，防止极端时间步时数值爆炸
    x0_pred = x0_pred.clamp(-5.0, 5.0)
    return x0_pred


# ─────────────────────────────────────────────
#  组合 Loss
# ─────────────────────────────────────────────

class PhysicsAwareLoss(nn.Module):
    """
    总损失 = L_diff + λ_vort * L_vort

    L_diff: MSE(ε_pred, ε_true)                   噪声预测主任务
    L_vort: MSE(ω(x0_pred), ω(x0_true))           涡量结构约束

    参数：
        lambda_vort: 涡量 loss 权重，建议从 0.1 开始
                     训练稳定后可以逐渐提高到 0.5
    """
    def __init__(self, lambda_vort: float = 0.1):
        super().__init__()
        self.lambda_vort = lambda_vort

    def forward(
        self,
        eps_pred:                    torch.Tensor,   # (B, T, 2, H, W) 预测噪声
        eps_true:                    torch.Tensor,   # (B, T, 2, H, W) 真实噪声
        x_t:                         torch.Tensor,   # (B, T, 2, H, W) 加噪流场
        x0_true:                     torch.Tensor,   # (B, T, 2, H, W) 干净流场
        t:                           torch.Tensor,   # (B,)             时间步
        sqrt_alpha_cumprod:          torch.Tensor,   # (num_steps,)
        sqrt_one_minus_alpha_cumprod: torch.Tensor,  # (num_steps,)
    ):
        # ── 1. 扩散主 loss（噪声空间）────────────────────────
        l_diff = F.mse_loss(eps_pred, eps_true)

        # ── 2. 反推 x0_pred（流场空间）──────────────────────
        x0_pred = pred_x0_from_eps(
            x_t, eps_pred,
            sqrt_alpha_cumprod, sqrt_one_minus_alpha_cumprod, t
        )

        # ── 3. 涡量 loss（对 x0 施加物理约束）───────────────
        vort_pred   = compute_vorticity(x0_pred)
        vort_true   = compute_vorticity(x0_true)
        l_vort      = F.mse_loss(vort_pred, vort_true)

        # ── 4. 加权求和 ──────────────────────────────────────
        # 注意：大 t（噪声多）时 x0_pred 误差大，涡量 loss 的信号质量低
        # 用 √ᾱ_t 作为涡量 loss 的置信权重，大 t 时自动降权
        s_a = sqrt_alpha_cumprod[t].mean()   # 标量，当前 batch 平均置信度
        l_vort_weighted = s_a * l_vort

        total = l_diff + self.lambda_vort * l_vort_weighted

        return total, {
            'loss_total': total.item(),
            'loss_diff':  l_diff.item(),
            'loss_vort':  l_vort.item(),
            'vort_weight': s_a.item(),   # 监控置信权重，方便 debug
        }

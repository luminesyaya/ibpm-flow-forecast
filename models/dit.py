"""
时空 Transformer 扩散模型 (Spatio-Temporal DiT) —— 修复版
═══════════════════════════════════════════════════════════
修复内容：
  [BUG1] 通道不匹配：条件帧(3ch) 和目标帧(2ch) 分开用各自的 patch_embed
  [BUG2] query_token 训练/推理语义不一致 → 直接删除，推理时用纯噪声输入
  [BUG3] norm_s2 / norm_t2 死代码 → 删除
  [B9]   DDPMScheduler.sample() DDIM 跳步时确保覆盖 t=0 和 t=T-1 端点
  [P8]   注意力回退：仅捕获 RuntimeError（SDPA 不支持时），不掩盖其他 bug

架构流程：
  Step1: cond_patch_embed(B,3,H,W)   → cond_token  (B, 1, N, D)
         noisy_patch_embed(B*T,2,H,W) → noisy_token (B, T, N, D)
  Step2: Prefix 拼接 → x (B, T+1, N, D)
  Step3: 位置编码（空间正余弦 + 时间正余弦）
  Step4: STBlock × depth，Re + timestep → AdaLN
  Step5: 取预测帧 token → PatchUnEmbed → (B, T, 2, H, W)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ─────────────────────────────────────────────
#  PatchEmbed（通用，按通道数分别实例化）
# ─────────────────────────────────────────────

class PatchEmbed(nn.Module):
    """
    (B, C, H, W) → (B, N_patch, D)
    用 Conv2d 实现非重叠分块投影
    """
    def __init__(self, in_channels: int, patch_size: int = 8,
                 embed_dim: int = 256, img_size: int = 192):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2   # 24×24 = 576
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                          # (B, D, H/p, W/p)
        x = rearrange(x, 'b d h w -> b (h w) d') # (B, N, D)
        return self.norm(x)


# ─────────────────────────────────────────────
#  PatchUnEmbed
# ─────────────────────────────────────────────

class PatchUnEmbed(nn.Module):
    """
    (B*T, N, D) → (B*T, out_channels, H, W)
    线性投影后 reshape 回空间图像
    """
    def __init__(self, out_channels: int = 2, patch_size: int = 8,
                 embed_dim: int = 256, n_patches_side: int = 24):
        super().__init__()
        self.ps  = patch_size
        self.nph = n_patches_side
        self.npw = n_patches_side
        self.oc  = out_channels
        self.proj = nn.Linear(embed_dim, out_channels * patch_size * patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B*T, N, D)
        x = self.proj(x)   # (B*T, N, oc*ps*ps)
        x = rearrange(
            x, 'b (nh nw) (c ph pw) -> b c (nh ph) (nw pw)',
            nh=self.nph, nw=self.npw,
            ph=self.ps,  pw=self.ps,
            c=self.oc
        )
        return x            # (B*T, 2, H, W)


# ─────────────────────────────────────────────
#  正余弦位置编码（1D，可复用于空间/时间）
# ─────────────────────────────────────────────

def sinusoidal_pos_embed_1d(seq_len: int, dim: int) -> torch.Tensor:
    """返回 (1, seq_len, dim) 的固定正余弦位置编码"""
    pos = torch.arange(seq_len).float().unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(seq_len, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)   # (1, L, D)


# ─────────────────────────────────────────────
#  Re 嵌入（物理条件 → AdaLN 参数）
# ─────────────────────────────────────────────

class ReEmbedding(nn.Module):
    """
    Re ∈ [0,1] 标量 → (B, D) 全局嵌入向量
    初始化为恒等（scale=0, shift=0），让模型从零学习物理调制
    """
    def __init__(self, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, re: torch.Tensor) -> torch.Tensor:
        # re: (B,) → (B, D)
        return self.net(re.unsqueeze(-1).float())


# ─────────────────────────────────────────────
#  扩散时间步嵌入
# ─────────────────────────────────────────────

class TimestepEmbedding(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.SiLU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) int
        half = self.embed_dim // 2
        freq = torch.exp(
            -math.log(10000) *
            torch.arange(half, device=t.device) / max(half - 1, 1)
        )
        args = t[:, None].float() * freq[None]
        emb  = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.net(emb)   # (B, D)


# ─────────────────────────────────────────────
#  多头自注意力
# ─────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale    = self.head_dim ** -0.5
        self.qkv  = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # [P8 修复] 仅捕获 SDPA 不支持的 RuntimeError，不掩盖真正的 bug
        try:
            x = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask,
                dropout_p=self.drop.p if self.training else 0.0
            )
        except RuntimeError:
            # 回退到手动 attention（SDPA 在特定输入 shape 或设备上可能不支持）
            attn = (q @ k.transpose(-2, -1)) * self.scale
            if mask is not None:
                attn = attn + mask
            attn = F.softmax(attn, dim=-1)
            attn = self.drop(attn)
            x    = attn @ v

        x = x.transpose(1, 2).reshape(B, N, D)
        return self.proj(x)


# ─────────────────────────────────────────────
#  时空 Transformer Block
# ─────────────────────────────────────────────

class STBlock(nn.Module):
    """
    空间注意力 → 时间注意力 → MLP
    每步用 AdaLN 注入 (Re + timestep) 联合条件
    """
    def __init__(self, embed_dim: int, n_heads: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        # 每个子模块一个 pre-norm（3个位置）
        self.norm_s = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm_t = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm_m = nn.LayerNorm(embed_dim, elementwise_affine=False)

        self.spatial_attn  = MultiHeadSelfAttention(embed_dim, n_heads, dropout)
        self.temporal_attn = MultiHeadSelfAttention(embed_dim, n_heads, dropout)

        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

        # AdaLN：条件向量 → 3对 (shift, scale)，共 6D
        self.adaLN_modulation = nn.Linear(embed_dim, 6 * embed_dim)
        nn.init.zeros_(self.adaLN_modulation.weight)
        nn.init.zeros_(self.adaLN_modulation.bias)

    def modulate(self, x: torch.Tensor,
                 shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, ada: torch.Tensor) -> torch.Tensor:
        """
        x:   (B, T_total, N, D)
        ada: (B, D)  Re + timestep 融合后的条件向量
        """
        B, T, N, D = x.shape

        # AdaLN 参数：6D → 3×(shift, scale)
        ss, sc, ts, tc, ms, mc = self.adaLN_modulation(ada).chunk(6, dim=-1)

        # ── 1. 空间注意力（帧内，每帧独立）──────────────────
        x_s = rearrange(x, 'b t n d -> (b t) n d')
        ss_bt = ss.unsqueeze(1).expand(B, T, D).reshape(B * T, D)
        sc_bt = sc.unsqueeze(1).expand(B, T, D).reshape(B * T, D)
        x_s = self.modulate(self.norm_s(x_s), ss_bt, sc_bt)
        x_s = self.spatial_attn(x_s)
        x = x + rearrange(x_s, '(b t) n d -> b t n d', b=B, t=T)

        # ── 2. 时间注意力（同位置跨帧）──────────────────────
        x_t = rearrange(x, 'b t n d -> (b n) t d')
        ts_bn = ts.unsqueeze(1).expand(B, N, D).reshape(B * N, D)
        tc_bn = tc.unsqueeze(1).expand(B, N, D).reshape(B * N, D)
        x_t = self.modulate(self.norm_t(x_t), ts_bn, tc_bn)
        x_t = self.temporal_attn(x_t)
        x = x + rearrange(x_t, '(b n) t d -> b t n d', b=B, n=N)

        # ── 3. MLP ───────────────────────────────────────────
        x_flat = rearrange(x, 'b t n d -> (b t n) 1 d')
        ms_btn = ms.unsqueeze(1).unsqueeze(1).expand(B, T, N, D).reshape(B * T * N, D)
        mc_btn = mc.unsqueeze(1).unsqueeze(1).expand(B, T, N, D).reshape(B * T * N, D)
        x_m = self.modulate(self.norm_m(x_flat), ms_btn, mc_btn)
        x_m = self.mlp(x_m)
        x = x + rearrange(x_m, '(b t n) 1 d -> b t n d', b=B, t=T, n=N)

        return x


# ─────────────────────────────────────────────
#  完整模型
# ─────────────────────────────────────────────

class CylinderFlowDiT(nn.Module):
    """
    修复版时空扩散 Transformer

    关键修复：
      - cond_patch_embed  处理 3ch 条件帧 (U0, V0, SDF)
      - noisy_patch_embed 处理 2ch 目标帧 (U, V)
      - 删除 query_token（训练/推理行为已统一）
      - 推理时直接从纯噪声 x_T 开始去噪
    """
    def __init__(
        self,
        img_size:      int   = 192,
        patch_size:    int   = 8,
        cond_channels: int   = 3,   # 条件帧通道：U0 + V0 + SDF
        out_channels:  int   = 2,   # 输出通道：U + V
        embed_dim:     int   = 256,
        depth:         int   = 4,
        n_heads:       int   = 8,
        T_pred:        int   = 20,
        mlp_ratio:     float = 4.0,
        dropout:       float = 0.1,
        diff_steps:    int   = 1000,
    ):
        super().__init__()
        self.T_pred    = T_pred
        self.embed_dim = embed_dim
        n_patches      = (img_size // patch_size) ** 2   # 576
        n_patches_side = img_size // patch_size           # 24

        # ── 条件/目标 分开 patch_embed ──────────────────────
        self.cond_patch_embed  = PatchEmbed(cond_channels, patch_size, embed_dim, img_size)
        self.noisy_patch_embed = PatchEmbed(out_channels,  patch_size, embed_dim, img_size)

        # ── 位置编码（固定正余弦，不占参数）──────────────────
        T_total = 1 + T_pred   # 21
        # 空间：(1, 1, N, D)，对所有帧 broadcast
        self.register_buffer(
            'spatial_pos_embed',
            sinusoidal_pos_embed_1d(n_patches, embed_dim).unsqueeze(0)
        )
        # 时间：(1, T_total, 1, D)，对所有 patch broadcast
        self.register_buffer(
            'temporal_pos_embed',
            sinusoidal_pos_embed_1d(T_total, embed_dim).unsqueeze(2)
        )

        # ── 条件嵌入：Re + 扩散时间步 ──────────────────────
        self.re_embed   = ReEmbedding(embed_dim)
        self.time_embed = TimestepEmbedding(embed_dim)
        # Re 和 timestep 融合投影
        self.cond_proj  = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.SiLU(),
        )

        # ── 时空 Transformer Blocks ──────────────────────────
        self.blocks   = nn.ModuleList([
            STBlock(embed_dim, n_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(embed_dim)

        # ── Patch Unembedding ────────────────────────────────
        self.patch_unembed = PatchUnEmbed(
            out_channels, patch_size, embed_dim, n_patches_side
        )

        self._init_weights()

    def _init_weights(self):
        # 跳过 adaLN_modulation 和 re_embed.net 的全局初始化
        # 这两者的权重已在构造函数中专门初始化为零
        skip_names = ["adaLN_modulation", "net"]

        for name, m in self.named_modules():
            if any(s in name for s in skip_names):
                continue

            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        noisy_target: torch.Tensor,   # (B, T, 2, H, W)  加噪后的目标帧
        timestep:     torch.Tensor,   # (B,)              扩散时间步
        condition:    torch.Tensor,   # (B, 3, H, W)      U0 + V0 + SDF
        re:           torch.Tensor,   # (B,)              归一化 Re ∈ [0,1]
    ) -> torch.Tensor:
        """
        返回预测值 ε_θ (或 v_θ)，shape: (B, T, 2, H, W)
        """
        B, T, C, H, W = noisy_target.shape

        # ── Step1: 条件帧 encode（3ch）──────────────────────
        cond_token = self.cond_patch_embed(condition)      # (B, N, D)
        cond_token = cond_token.unsqueeze(1)               # (B, 1, N, D)

        # ── Step1: 加噪目标帧 encode（2ch）──────────────────
        noisy_flat  = rearrange(noisy_target, 'b t c h w -> (b t) c h w')
        noisy_token = self.noisy_patch_embed(noisy_flat)   # (B*T, N, D)
        noisy_token = rearrange(noisy_token, '(b t) n d -> b t n d', b=B, t=T)

        # ── Step2: Prefix 拼接 ──────────────────────────────
        # (B,1,N,D) cat (B,T,N,D) → (B, T+1, N, D)
        x = torch.cat([cond_token, noisy_token], dim=1)

        # ── Step3: 位置编码 ─────────────────────────────────
        x = x + self.spatial_pos_embed    # (1,1,N,D) broadcast
        x = x + self.temporal_pos_embed   # (1,T+1,1,D) broadcast

        # ── 条件向量：Re + timestep 融合 ─────────────────────
        re_vec = self.re_embed(re)                                  # (B, D)
        t_emb  = self.time_embed(timestep)                         # (B, D)
        ada    = self.cond_proj(torch.cat([re_vec, t_emb], dim=-1)) # (B, D)

        # ── Step4: 时空 Transformer ─────────────────────────
        for blk in self.blocks:
            x = blk(x, ada)

        x = self.norm_out(x)

        # ── Step5: 只取预测帧 token，解码为流场 ─────────────
        pred_token = x[:, 1:, :, :]                          # (B, T, N, D)
        pred_token = rearrange(pred_token, 'b t n d -> (b t) n d')
        pred_field = self.patch_unembed(pred_token)           # (B*T, 2, H, W)
        pred_field = rearrange(pred_field, '(b t) c h w -> b t c h w', b=B, t=T)

        return pred_field   # (B, T, 2, H, W)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
#  DDPM 调度器
# ─────────────────────────────────────────────

class DDPMScheduler:
    """
    线性 beta 调度的 DDPM
    训练：q(x_t | x_0) 加噪
    推理：逐步去噪（支持 DDIM 加速）

    [B9 修复] sample() 确保 DDIM 跳步时覆盖 t=0 和 t=T-1 两个端点
    """
    def __init__(self, num_steps: int = 1000,
                 beta_start: float = 1e-4,
                 beta_end:   float = 0.02,
                 device: str = 'cpu'):
        self.num_steps = num_steps
        betas         = torch.linspace(beta_start, beta_end, num_steps, device=device)
        alphas        = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)

        self.register = {
            'betas':                        betas,
            'alphas':                       alphas,
            'alpha_cumprod':                alpha_cumprod,
            'sqrt_alpha_cumprod':           alpha_cumprod.sqrt(),
            'sqrt_one_minus_alpha_cumprod': (1 - alpha_cumprod).sqrt(),
        }

    def _g(self, key):
        return self.register[key]

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor,
                  t: torch.Tensor) -> torch.Tensor:
        """
        训练时前向加噪：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
        x0, noise: (B, T, 2, H, W)
        t:         (B,)
        """
        s_a = self._g('sqrt_alpha_cumprod')[t].view(-1, 1, 1, 1, 1)
        s_b = self._g('sqrt_one_minus_alpha_cumprod')[t].view(-1, 1, 1, 1, 1)
        return s_a * x0 + s_b * noise

    @torch.no_grad()
    def denoise_step(self, model_out: torch.Tensor,
                     x_t: torch.Tensor, t: int) -> torch.Tensor:
        """DDPM 单步去噪"""
        dev    = x_t.device
        beta_t = self._g('betas')[t].to(dev)
        a_t    = self._g('alphas')[t].to(dev)
        ab_t   = self._g('alpha_cumprod')[t].to(dev)
        s1mb   = self._g('sqrt_one_minus_alpha_cumprod')[t].to(dev)

        mean = (x_t - beta_t / s1mb * model_out) / (a_t.sqrt() + 1e-8)

        if t > 0:
            ab_prev = self._g('alpha_cumprod')[t - 1].to(dev)
            sigma   = ((1 - ab_prev) / (1 - ab_t) * beta_t).sqrt()
            return mean + sigma * torch.randn_like(x_t)
        else:
            return mean

    @torch.no_grad()
    def sample(self, model: nn.Module, condition: torch.Tensor,
               re: torch.Tensor, shape: tuple,
               device: str, ddim_steps: int = None) -> torch.Tensor:
        """
        完整推理：从纯噪声 x_T 逐步去噪到 x_0
        直接用 randn 初始化，不再依赖 query_token

        [B9 修复] DDIM 跳步时强制包含 t=0 和 t=num_steps-1 两个端点

        shape: (B, T, 2, H, W)
        """
        import numpy as _np

        x = torch.randn(shape, device=device)
        model.eval()

        if ddim_steps is None or ddim_steps >= self.num_steps:
            # 完整步数：从 T-1 到 0 逐步去噪
            step_indices = list(range(self.num_steps - 1, -1, -1))
        else:
            # [B9 修复] DDIM 加速：确保包含 t=0 和 t=T-1 两个端点
            raw = _np.linspace(0, self.num_steps - 1, ddim_steps)
            step_indices = sorted(set(int(round(v)) for v in raw))
            step_indices = list(reversed(step_indices))

        for t_idx in step_indices:
            t_tensor = torch.full((shape[0],), t_idx,
                                  dtype=torch.long, device=device)
            eps_pred = model(x, t_tensor, condition, re)
            x = self.denoise_step(eps_pred, x, t_idx)

        return x   # (B, T, 2, H, W)


# ─────────────────────────────────────────────
#  快速验证（shape check）
# ─────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    model = CylinderFlowDiT(
        img_size=192, patch_size=8,
        cond_channels=3, out_channels=2,
        embed_dim=256, depth=4, n_heads=8, T_pred=20,
    ).to(device)

    print(f'参数量: {model.count_parameters() / 1e6:.2f} M')

    # 构造假数据
    B, T = 2, 20
    noisy = torch.randn(B, T, 2, 192, 192, device=device)
    cond  = torch.randn(B, 3, 192, 192, device=device)
    t     = torch.randint(0, 1000, (B,), device=device)
    re    = torch.rand(B, device=device)

    out = model(noisy, t, cond, re)
    print(f'输出 shape: {out.shape}')   # 期望 (2, 20, 2, 192, 192)

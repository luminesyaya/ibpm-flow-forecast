"""
训练入口 —— v-prediction 版本（已修复）
═══════════════════════════════════════════════════════════
修复内容：
  1. [B7] 导入 models.losses_v_prediction 的 PhysicsAwareLoss（v-prediction 专用）
  2. [B2] validate 函数现在正确计算 v_pred / v_true，与训练行为一致
  3. 优化：sqrt_* 不再每 epoch 重复 .to(device)

用法:
    python train_py_v_prediction.py --config configs/default.yaml
    python train_py_v_prediction.py --config configs/default.yaml --resume checkpoints/last.pth
"""

import os
import sys
import time
import math
import argparse
import yaml
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

sys.path.insert(0, str(Path(__file__).parent))
from data.dataset  import build_dataloaders
from models.dit    import CylinderFlowDiT, DDPMScheduler
# ── [B7 修复] 从 v-prediction 专用 loss 模块导入 ──────────
from models.losses_v_prediction import PhysicsAwareLoss


# ─────────────────────────────────────────────
#  日志
# ─────────────────────────────────────────────

def setup_logger(log_dir: str):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(log_dir, 'train.log')),
        ]
    )
    return logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  学习率：warmup + 余弦退火
# ─────────────────────────────────────────────

def get_lr(optimizer):
    return optimizer.param_groups[0]['lr']

def cosine_lr_with_warmup(optimizer, step, warmup_steps,
                           total_steps, base_lr, min_lr):
    if step < warmup_steps:
        lr = base_lr * step / max(1, warmup_steps)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg['lr'] = lr
    return lr


# ─────────────────────────────────────────────
#  训练一个 epoch
# ─────────────────────────────────────────────

def train_one_epoch(model, scheduler, criterion, loader,
                    optimizer, scaler, device, cfg, logger,
                    global_step, epoch):
    model.train()
    accum_steps = cfg.get('grad_accum_steps', 1)
    log_freq    = cfg.get('log_freq', 50)
    diff_steps  = cfg['diff_steps']

    # 从调度器取出预计算系数（已在正确 device 上）
    sqrt_ac   = scheduler.register['sqrt_alpha_cumprod']
    sqrt_1mac = scheduler.register['sqrt_one_minus_alpha_cumprod']

    epoch_losses = {k: 0.0 for k in
                    ['loss_total', 'loss_diff', 'loss_vort']}
    n_batches = 0

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(loader):
        condition = batch['condition'].to(device)   # (B, 3, H, W)
        x0        = batch['target'].to(device)      # (B, T, 2, H, W)  干净流场
        re        = batch['re'].to(device)           # (B,)

        B = x0.shape[0]

        # 随机时间步
        t = torch.randint(0, diff_steps, (B,), device=device)

        # 前向加噪
        noise = torch.randn_like(x0)
        x_t   = scheduler.add_noise(x0, noise, t)   # (B, T, 2, H, W)

        # ── 计算真实 v（v-prediction 的目标）────────────────────
        # v = √ᾱ·ε − √(1-ᾱ)·x0
        sqrt_ac_t = sqrt_ac[t].view(-1, 1, 1, 1, 1)    # (B,1,1,1,1)
        sqrt_b_t  = sqrt_1mac[t].view(-1, 1, 1, 1, 1)
        v_true = sqrt_ac_t * noise - sqrt_b_t * x0

        # 前向传播：预测 v
        with autocast(enabled=cfg.get('use_amp', True)):
            v_pred = model(x_t, t, condition, re)  # 模型输出 v

            total_loss, loss_dict = criterion(
                v_pred, v_true,
                x_t, x0, t,
                sqrt_ac, sqrt_1mac,
            )
            total_loss = total_loss / accum_steps

        # 反向传播
        scaler.scale(total_loss).backward()

        if (batch_idx + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),
                                     cfg.get('grad_clip', 1.0))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            cosine_lr_with_warmup(
                optimizer, global_step,
                cfg.get('warmup_steps', 500),
                cfg['total_steps'],
                cfg['lr'], cfg.get('min_lr', 1e-6)
            )
            global_step += 1

        for k in epoch_losses:
            epoch_losses[k] += loss_dict.get(k, 0.0)
        n_batches += 1

        if (batch_idx + 1) % log_freq == 0:
            lr_now = get_lr(optimizer)
            logger.info(
                f"Epoch {epoch} | Step {global_step} | "
                f"total={loss_dict['loss_total']:.4f}  "
                f"diff={loss_dict['loss_diff']:.4f}  "
                f"vort={loss_dict['loss_vort']:.4f}  "
                f"lr={lr_now:.2e}"
            )
            if HAS_WANDB and cfg.get('use_wandb', False):
                wandb.log(
                    {'train/' + k: v for k, v in loss_dict.items()}
                    | {'train/lr': lr_now, 'step': global_step}
                )

    avg = {k: v / n_batches for k, v in epoch_losses.items()}
    return avg, global_step


# ─────────────────────────────────────────────
#  验证  [B2 修复 — 使用 v_pred / v_true]
# ─────────────────────────────────────────────

@torch.no_grad()
def validate(model, scheduler, criterion, loader, device, cfg):
    model.eval()
    diff_steps = cfg['diff_steps']

    sqrt_ac   = scheduler.register['sqrt_alpha_cumprod']
    sqrt_1mac = scheduler.register['sqrt_one_minus_alpha_cumprod']

    total_losses = {k: 0.0 for k in
                    ['loss_total', 'loss_diff', 'loss_vort']}
    n_batches = 0

    for batch in loader:
        condition = batch['condition'].to(device)
        x0        = batch['target'].to(device)
        re        = batch['re'].to(device)
        B         = x0.shape[0]

        t     = torch.randint(0, diff_steps, (B,), device=device)
        noise = torch.randn_like(x0)
        x_t   = scheduler.add_noise(x0, noise, t)

        # ── [B2 修复] 计算 v_pred 和 v_true，而不是 eps_pred 和 noise ──
        sqrt_ac_t = sqrt_ac[t].view(-1, 1, 1, 1, 1)
        sqrt_b_t  = sqrt_1mac[t].view(-1, 1, 1, 1, 1)
        v_true = sqrt_ac_t * noise - sqrt_b_t * x0

        with autocast(enabled=cfg.get('use_amp', True)):
            v_pred = model(x_t, t, condition, re)
            _, loss_dict = criterion(
                v_pred, v_true,
                x_t, x0, t,
                sqrt_ac, sqrt_1mac,
            )

        for k in total_losses:
            total_losses[k] += loss_dict.get(k, 0.0)
        n_batches += 1

    return {k: v / n_batches for k, v in total_losses.items()}


# ─────────────────────────────────────────────
#  Checkpoint
# ─────────────────────────────────────────────

def save_checkpoint(state, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)

def load_checkpoint(path, model, optimizer, scaler):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scaler.load_state_dict(ckpt['scaler'])
    return ckpt['epoch'], ckpt['global_step'], ckpt.get('best_val_loss', float('inf'))


# ─────────────────────────────────────────────
#  主函数
# ─────────────────────────────────────────────

def main(cfg):
    device = torch.device(
        cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    )
    logger = setup_logger(cfg.get('log_dir', 'logs'))
    logger.info(f"设备: {device}")

    # ── 数据 ──────────────────────────────────
    logger.info("加载数据...")
    train_loader, val_loader, test_loader, normalizer = build_dataloaders(cfg)
    logger.info(f"训练: {len(train_loader.dataset)} | 验证: {len(val_loader.dataset)}")

    norm_path = os.path.join(cfg.get('ckpt_dir', 'checkpoints'), 'normalizer.npz')
    normalizer.save(norm_path)

    # ── 模型 ──────────────────────────────────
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
    logger.info(f"参数量: {model.count_parameters()/1e6:.2f} M")

    # ── 调度器 + Loss ─────────────────────────
    diff_scheduler = DDPMScheduler(
        num_steps  = cfg.get('diff_steps', 1000),
        beta_start = cfg.get('beta_start', 1e-4),
        beta_end   = cfg.get('beta_end', 0.02),
        device     = device,
    )
    criterion = PhysicsAwareLoss(
        lambda_vort = cfg.get('lambda_vort', 0.1),
    ).to(device)

    # ── 优化器 ────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = cfg.get('lr', 1e-4),
        weight_decay = cfg.get('weight_decay', 1e-4),
        betas        = (0.9, 0.999),
    )
    scaler = GradScaler(enabled=cfg.get('use_amp', True))

    # ── 续训 ──────────────────────────────────
    start_epoch   = 0
    global_step   = 0
    best_val_loss = float('inf')
    resume_path   = cfg.get('resume', None)
    if resume_path and os.path.exists(resume_path):
        start_epoch, global_step, best_val_loss = load_checkpoint(
            resume_path, model, optimizer, scaler
        )
        logger.info(f"续训: epoch={start_epoch} step={global_step}")

    n_epochs = cfg.get('n_epochs', 200)
    cfg['total_steps'] = (
        n_epochs * len(train_loader) // cfg.get('grad_accum_steps', 1)
    )

    # ── WandB ─────────────────────────────────
    if HAS_WANDB and cfg.get('use_wandb', False):
        wandb.init(
            project = cfg.get('wandb_project', 'cylinder-flow-dit'),
            name    = cfg.get('run_name', 'default'),
            config  = cfg,
        )

    # ── 训练循环 ──────────────────────────────
    logger.info(f"开始训练，共 {n_epochs} epochs")
    ckpt_dir = cfg.get('ckpt_dir', 'checkpoints')

    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()

        train_losses, global_step = train_one_epoch(
            model, diff_scheduler, criterion,
            train_loader, optimizer, scaler,
            device, cfg, logger, global_step, epoch,
        )
        val_losses = validate(
            model, diff_scheduler, criterion,
            val_loader, device, cfg,
        )

        elapsed = time.time() - t0
        logger.info(
            f"[Epoch {epoch}] "
            f"train={train_losses['loss_total']:.4f} "
            f"val={val_losses['loss_total']:.4f}  "
            f"({elapsed:.1f}s)"
        )

        if HAS_WANDB and cfg.get('use_wandb', False):
            wandb.log({
                'epoch': epoch,
                **{'train_epoch/' + k: v for k, v in train_losses.items()},
                **{'val/' + k: v for k, v in val_losses.items()},
            })

        # 最优模型
        if val_losses['loss_total'] < best_val_loss:
            best_val_loss = val_losses['loss_total']
            save_checkpoint({
                'epoch': epoch, 'global_step': global_step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'best_val_loss': best_val_loss,
                'cfg': cfg,
            }, os.path.join(ckpt_dir, 'best.pth'))
            logger.info(f"  ✓ 最优模型 val={best_val_loss:.4f}")

        # 定期保存
        if (epoch + 1) % cfg.get('save_every', 10) == 0:
            save_checkpoint({
                'epoch': epoch, 'global_step': global_step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'best_val_loss': best_val_loss,
                'cfg': cfg,
            }, os.path.join(ckpt_dir, f'epoch_{epoch:04d}.pth'))

        # last.pth（续训用，每 epoch 保存）
        save_checkpoint({
            'epoch': epoch + 1, 'global_step': global_step,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(),
            'best_val_loss': best_val_loss,
            'cfg': cfg,
        }, os.path.join(ckpt_dir, 'last.pth'))

    logger.info("训练完成！")
    if HAS_WANDB and cfg.get('use_wandb', False):
        wandb.finish()


# ─────────────────────────────────────────────
#  入口
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.resume:
        cfg['resume'] = args.resume

    main(cfg)

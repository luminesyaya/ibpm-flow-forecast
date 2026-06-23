"""
将 ibpm 仿真输出转换为标准的 flow.npy 格式
支持两种常见 ibpm 输出格式：
  - Tecplot ASCII (.dat/.plt)
  - 原始二进制 (q 文件 + grid 文件)

使用示例:
    # Tecplot 格式（最常见）
    python preprocess.py \
        --input_dir data_final_192_150/ \
        --output_dir data_processed/Re150/ \
        --format tecplot \
        --nx 192 --ny 192

    # 多个Re批量处理
    python preprocess.py \
        --input_dir simulations/ \
        --output_dir data_processed/ \
        --format tecplot \
        --nx 192 --ny 192 \
        --re_list 100 150 200 300

输出:
    data_processed/Re150/flow.npy   shape=(T, 2, 192, 192)  float32
"""

import os
import re
import sys
import glob
import argparse
import numpy as np
from pathlib import Path


# ─────────────────────────────────────────────
#  Tecplot ASCII 格式解析  [B10 修复 — 更鲁棒的数据检测]
# ─────────────────────────────────────────────

def parse_tecplot_file(filepath: str, nx: int, ny: int) -> np.ndarray:
    """
    解析单个 Tecplot ASCII 文件，提取 U、V 速度场
    返回: (2, H, W) float32
    ibpm 输出格式通常为:
        VARIABLES = "X" "Y" "U" "V" "P" (可能还有其他列)
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    # 找到变量名行
    var_line = None
    data_start = 0
    col_u, col_v = 2, 3   # 默认 U在第3列，V在第4列（0-indexed）

    for i, line in enumerate(lines):
        line_upper = line.strip().upper()
        if 'VARIABLES' in line_upper:
            var_line = line
            # 解析列名顺序
            parts = re.findall(r'"(\w+)"', line)
            parts_upper = [p.upper() for p in parts]
            if 'U' in parts_upper:
                col_u = parts_upper.index('U')
            if 'V' in parts_upper:
                col_v = parts_upper.index('V')

    # ── [B10 修复] 更鲁棒的数据起始检测 ──────────────────────
    # 找到 ZONE 行之后的第一块连续数值行
    data_start = None
    zone_seen = False
    for i, line in enumerate(lines):
        line_upper = line.strip().upper()
        if 'ZONE' in line_upper:
            zone_seen = True
            continue
        if zone_seen and line.strip() and not line.strip().startswith('#'):
            # 尝试解析第一个 token 是否为数值
            tokens = line.strip().split()
            try:
                float(tokens[0])
                data_start = i
                break
            except (ValueError, IndexError):
                continue

    if data_start is None:
        raise ValueError(f"无法在 {filepath} 中定位数据起始行")

    # 读取数值数据
    data = []
    for line in lines[data_start:]:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            vals = [float(v) for v in line.split()]
            if len(vals) > max(col_u, col_v):
                data.append(vals)
        except ValueError:
            continue

    data = np.array(data, dtype=np.float32)

    if len(data) != nx * ny:
        # 尝试最后 nx*ny 行
        data = data[-nx*ny:]

    if len(data) != nx * ny:
        raise ValueError(f"数据行数 {len(data)} 与 {nx}×{ny}={nx*ny} 不匹配: {filepath}")

    U = data[:, col_u].reshape(ny, nx)   # (H, W)
    V = data[:, col_v].reshape(ny, nx)

    return np.stack([U, V], axis=0).astype(np.float32)   # (2, H, W)


def process_tecplot_dir(input_dir: str, nx: int, ny: int,
                         file_pattern: str = '*.dat') -> np.ndarray:
    """
    将目录中所有 Tecplot 文件按时间排序后合并为 (T, 2, H, W)
    """
    files = sorted(glob.glob(os.path.join(input_dir, file_pattern)))
    if not files:
        files = sorted(glob.glob(os.path.join(input_dir, '*.plt')))
    if not files:
        files = sorted(glob.glob(os.path.join(input_dir, '*.txt')))

    if not files:
        raise FileNotFoundError(f"在 {input_dir} 中未找到数据文件")

    print(f"  找到 {len(files)} 个时间步文件")
    frames = []
    for i, fpath in enumerate(files):
        if (i + 1) % 100 == 0:
            print(f"  处理进度: {i+1}/{len(files)}")
        try:
            frame = parse_tecplot_file(fpath, nx, ny)
            frames.append(frame)
        except Exception as e:
            print(f"  警告: 跳过文件 {fpath}: {e}")

    if not frames:
        raise RuntimeError("没有成功解析任何文件")

    return np.stack(frames, axis=0).astype(np.float32)   # (T, 2, H, W)


# ─────────────────────────────────────────────
#  ibpm 二进制 q 文件格式（备选）
# ─────────────────────────────────────────────

def parse_ibpm_binary(q_file: str, nx: int, ny: int) -> np.ndarray:
    """
    解析 ibpm 的二进制 q 文件（流函数+涡量 → 转换为 UV）
    注意：ibpm 内部存储的是涡量(flux)，需要根据具体版本调整
    """
    with open(q_file, 'rb') as f:
        data = np.fromfile(f, dtype=np.float64)

    n_expected = (nx + 1) * ny + nx * (ny + 1)
    if len(data) == n_expected:
        # 提取 u-flux 和 v-flux（交错网格），插值到 cell-center
        u_flux = data[:(nx+1)*ny].reshape(ny, nx+1)
        v_flux = data[(nx+1)*ny:].reshape(ny+1, nx)
        U = 0.5 * (u_flux[:, :-1] + u_flux[:, 1:])   # (ny, nx)
        V = 0.5 * (v_flux[:-1, :] + v_flux[1:, :])
    elif len(data) == nx * ny * 2:
        # 已经是 cell-centered UV
        U = data[:nx*ny].reshape(ny, nx)
        V = data[nx*ny:].reshape(ny, nx)
    else:
        raise ValueError(f"未知的 q 文件格式，数据长度={len(data)}")

    return np.stack([U, V], axis=0).astype(np.float32)


# ─────────────────────────────────────────────
#  质量检查
# ─────────────────────────────────────────────

def quality_check(flow: np.ndarray, re: int):
    """对处理后的流场做基本物理合理性检查"""
    T, C, H, W = flow.shape
    U = flow[:, 0]
    V = flow[:, 1]

    print(f"\n  ── Re={re} 质量检查 ──")
    print(f"  形状:  {flow.shape}")
    print(f"  U 范围: [{U.min():.3f}, {U.max():.3f}]  均值: {U.mean():.3f}")
    print(f"  V 范围: [{V.min():.3f}, {V.max():.3f}]  均值: {V.mean():.3f}")
    print(f"  NaN数量: {np.isnan(flow).sum()}")
    print(f"  Inf数量: {np.isinf(flow).sum()}")

    # 检查是否存在卡门涡街特征（V的时间标准差应不为零）
    v_std = V.std(axis=0).mean()
    if v_std < 1e-6:
        print(f"  ⚠️  警告: V分量时间标准差极小 ({v_std:.2e})，可能尚未进入涡街阶段")
    else:
        print(f"  ✓  V 时间标准差: {v_std:.4f}（涡街特征存在）")


# ─────────────────────────────────────────────
#  主函数
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='ibpm 数据预处理')
    parser.add_argument('--input_dir',    type=str, required=True,
                        help='仿真输出根目录')
    parser.add_argument('--output_dir',   type=str, required=True,
                        help='处理后数据保存目录')
    parser.add_argument('--format',       type=str, default='tecplot',
                        choices=['tecplot', 'binary'],
                        help='文件格式')
    parser.add_argument('--nx',           type=int, default=192)
    parser.add_argument('--ny',           type=int, default=192)
    parser.add_argument('--re_list',      type=int, nargs='+',
                        default=[150],
                        help='要处理的雷诺数列表，每个Re对应一个子目录')
    parser.add_argument('--file_pattern', type=str, default='*.dat')
    parser.add_argument('--skip_steps',  type=int, default=0,
                        help='跳过前N步（丢弃过渡段）')
    args = parser.parse_args()

    for re in args.re_list:
        print(f"\n处理 Re={re}...")

        # 输入目录
        re_input = os.path.join(args.input_dir, f'Re{re}')
        if not os.path.exists(re_input):
            re_input = args.input_dir   # 单Re模式

        # 输出目录
        re_output = os.path.join(args.output_dir, f'Re{re}')
        Path(re_output).mkdir(parents=True, exist_ok=True)

        # 解析流场
        if args.format == 'tecplot':
            flow = process_tecplot_dir(re_input, args.nx, args.ny,
                                        args.file_pattern)
        else:
            q_files = sorted(glob.glob(os.path.join(re_input, 'q*.bin')))
            frames  = [parse_ibpm_binary(f, args.nx, args.ny) for f in q_files]
            flow    = np.stack(frames, axis=0)

        # 跳过过渡段
        if args.skip_steps > 0:
            flow = flow[args.skip_steps:]
            print(f"  丢弃前 {args.skip_steps} 步后，剩余 {len(flow)} 帧")

        # 质量检查
        quality_check(flow, re)

        # 保存
        save_path = os.path.join(re_output, 'flow.npy')
        np.save(save_path, flow)
        print(f"  ✓ 保存: {save_path}  shape={flow.shape}  "
              f"大小={flow.nbytes/1024**2:.1f} MB")

    print("\n全部处理完成！")


if __name__ == '__main__':
    main()

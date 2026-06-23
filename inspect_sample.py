"""
检查测试集里一个样本的真实形状 —— 在 sample.py 推理前先跑这个
═══════════════════════════════════════════════════════════
用法（在 ibpm-flow-forecast/ 目录下）：

    python inspect_sample.py --config configs/default.yaml --split test --sample_idx 0

会打印出 condition / target / sdf / re / t0 的真实 shape 和 dtype，
你可以拿这个跟 sample.py 里假设的形状对比，确认一致再去跑推理。
"""

import sys
import argparse
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data.dataset import CylinderFlowDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--sample_idx', type=int, default=0)
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    ds = CylinderFlowDataset(
        data_root       = cfg['data_root'],
        re_list         = cfg['re_list'],
        re_range        = tuple(cfg.get('re_range', [100, 1000])),
        T_pred          = cfg.get('T_pred', 20),
        n_samples       = cfg.get('n_samples', 200),
        sdf_source      = cfg.get('sdf_source', 'analytic'),
        cylinder_params = cfg.get('cylinder_params', None),
        split           = args.split,
        val_ratio       = cfg.get('val_ratio', 0.15),
        seed            = cfg.get('seed', 42),
        data_format     = cfg.get('data_format', 'ibpm'),
    )

    print(f"\n[{args.split} 集] 共 {len(ds)} 个样本，有效 sample_idx 范围: 0 ~ {len(ds)-1}\n")

    if args.sample_idx >= len(ds):
        print(f"⚠️  --sample_idx={args.sample_idx} 超出范围！")
        return

    sample = ds[args.sample_idx]

    print("=" * 60)
    print(f"样本 idx={args.sample_idx} 的实际形状：")
    print("=" * 60)
    for k, v in sample.items():
        if hasattr(v, 'shape'):
            print(f"  {k:12s}: shape={tuple(v.shape)}  dtype={v.dtype}")
        else:
            print(f"  {k:12s}: {v}  (type={type(v).__name__})")

    print("\n── 期望值对照（sample.py 里假设的形状）──")
    print(f"  condition   : (3, {cfg.get('img_size',192)}, {cfg.get('img_size',192)})")
    print(f"  target      : ({cfg.get('T_pred',20)}, 2, {cfg.get('img_size',192)}, {cfg.get('img_size',192)})")
    print(f"  sdf         : (1, {cfg.get('img_size',192)}, {cfg.get('img_size',192)})")
    print(f"  re          : 标量 float")
    print(f"  t0          : 标量 int")

    cond_ok = tuple(sample['condition'].shape) == (3, cfg.get('img_size',192), cfg.get('img_size',192))
    targ_ok = tuple(sample['target'].shape) == (cfg.get('T_pred',20), 2, cfg.get('img_size',192), cfg.get('img_size',192))

    print("\n" + ("✅ 形状匹配，可以放心跑 sample.py" if (cond_ok and targ_ok)
                  else "❌ 形状不匹配！请检查 config 或数据，不要直接跑 sample.py"))


if __name__ == '__main__':
    main()
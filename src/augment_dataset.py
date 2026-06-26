#!/usr/bin/env python3
"""
数据集扩容：x 轴镜像翻转生成对称样本

物理背景：
  7×7 手性蜂窝正方形板，x 轴方向压缩加载（左端固定，右端 U1=-10 位移）。
  关于 x 轴的镜像翻转（y → -y）不改变问题的标量解：
    - strain_energy (应变能)
    - E_eff        (等效杨氏模量)
    - poisson      (泊松比)
    - mass         (结构质量)

输入参数布局：
  params (N, 98)  → 前半 49 列为 tt (厚度)，后半 49 列为 rr (半径)
  reshape 为 7×7 网格时采用行主序 (C-order)：
    grid[i, j] = flat[i*7 + j]   其中 i = x 方向索引, j = y 方向索引

变换规则：
  关于 x 轴对称 → 翻转 y 维度 → grid[:, ::-1]

用法：
  python src/augment_dataset.py                           # 默认输入/输出
  python src/augment_dataset.py --input mpdata/dataset.npz --output mpdata/dataset_aug.npz
"""

import argparse
import csv
import os
import sys

import numpy as np


def mirror_params(params: np.ndarray, grid_size: int = 7) -> np.ndarray:
    """
    关于 x 轴镜像翻转参数矩阵。

    对每个样本：
      1. 将前 n_cells 个 tt 值 reshape 为 (7, 7)，翻转 y 轴后展平
      2. 将后 n_cells 个 rr 值 reshape 为 (7, 7)，翻转 y 轴后展平
      3. 重新拼接

    参数:
        params:    (N, 2 * grid_size^2) 参数矩阵
        grid_size: 网格尺寸 (默认 7)

    返回:
        params_mirror: (N, 2 * grid_size^2) 镜像后的参数矩阵
    """
    n_cells = grid_size * grid_size            # 49
    n = params.shape[0]

    # 分离 tt / rr
    tt = params[:, :n_cells]                   # (N, 49)
    rr = params[:, n_cells:]                   # (N, 49)

    # reshape → 镜像 (翻转 y 轴, axis=2) → 展平
    tt_grid = tt.reshape(n, grid_size, grid_size)       # (N, 7, 7)
    rr_grid = rr.reshape(n, grid_size, grid_size)       # (N, 7, 7)

    tt_mirror = tt_grid[:, :, ::-1]                     # 沿 y 翻转
    rr_mirror = rr_grid[:, :, ::-1]

    tt_flat = tt_mirror.reshape(n, n_cells)             # (N, 49)
    rr_flat = rr_mirror.reshape(n, n_cells)

    return np.column_stack([tt_flat, rr_flat])          # (N, 98)


def main():
    parser = argparse.ArgumentParser(
        description='x 轴镜像扩容手性蜂窝数据集')
    parser.add_argument(
        '--input', default='mpdata/dataset_0521_500.npz',
        help='原始数据集路径 (默认 mpdata/dataset.npz)')
    parser.add_argument(
        '--output', default='mpdata/dataset_0521_500_aug.npz',
        help='扩容数据集输出路径 (默认 mpdata/dataset_aug.npz)')
    parser.add_argument(
        '--summary', default=None,
        help='同步输出的 CSV 汇总 (默认 <output_stem>_summary.csv)')
    parser.add_argument(
        '--seed', type=int, default=42,
        help='随机种子 (用于打乱样本顺序)')
    args = parser.parse_args()

    # ---- 自动推断 CSV 路径 ----
    if args.summary is None:
        output_dir = os.path.dirname(args.output) or '.'
        output_stem = os.path.splitext(os.path.basename(args.output))[0]
        args.summary = os.path.join(output_dir, f'{output_stem}_summary.csv')

    # ---- 查找输入文件 ----
    input_path = args.input
    for alt in [input_path,
                os.path.join('..', input_path)]:
        if os.path.exists(alt):
            input_path = alt
            break
    else:
        print(f'错误：未找到输入文件 {args.input}')
        sys.exit(1)

    print(f'加载原始数据集: {input_path}')
    data = np.load(input_path)
    original_keys = list(data.keys())
    print(f'  包含字段: {original_keys}')

    params = data['params']                         # (N, 98)
    n_original = params.shape[0]

    # ---- 生成镜像参数 ----
    print(f'  原始样本数: {n_original}')
    print(f'  对 {n_original} 个样本执行 x 轴镜像...')
    params_mirror = mirror_params(params, grid_size=7)
    print(f'  镜像参数形状: {params_mirror.shape}')

    # ---- 堆叠并打乱 ----
    np.random.seed(args.seed)

    # 构建扩容后的参数 (先原始再镜像，然后统一打乱)
    all_params = np.vstack([params, params_mirror])   # (2N, 98)
    total_samples = all_params.shape[0]

    # 生成打乱索引
    shuffle_idx = np.random.permutation(total_samples)
    all_params = all_params[shuffle_idx]

    print(f'  总样本数: {total_samples}  (原始 {n_original} + 镜像 {n_original})')
    print(f'  样本已随机打乱 (seed={args.seed})')

    # ---- 复制其他字段并同步打乱 ----
    # 输出字段映射（与 run_dataset.py build_summary() 一致）
    output_arrays = {'params': all_params}

    for key in original_keys:
        if key == 'params':
            continue
        original_arr = data[key]                     # (N,) 或 (N, ...)
        # 标量输出在镜像下不变 → 直接复制一份
        duplicated = np.concatenate([original_arr, original_arr], axis=0)
        output_arrays[key] = duplicated[shuffle_idx]

    # ---- 保存 .npz ----
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    np.savez(args.output, **output_arrays)
    print(f'\n扩容数据集已保存: {args.output}')
    for k, v in output_arrays.items():
        print(f'  {k}: {v.shape}  dtype={v.dtype}')

    # ---- 保存 CSV 汇总 ----
    print(f'\n生成 CSV 汇总: {args.summary}')
    n_cells = 49
    # 重建 sample_id 映射：扩容后 sample_id 0..n_original-1 对应原始样本
    # sample_id n_original..2*n_original-1 对应镜像样本
    sample_source = np.empty(total_samples, dtype=object)
    for new_idx, old_idx in enumerate(shuffle_idx):
        if old_idx < n_original:
            sample_source[new_idx] = f'original-{old_idx}'
        else:
            sample_source[new_idx] = f'mirror-{old_idx - n_original}'

    csv_rows = []
    for i in range(total_samples):
        row = {
            'aug_id': i,
            'source': sample_source[i],
        }
        for key in output_arrays:
            if key == 'params':
                continue
            val = output_arrays[key][i]
            if np.isnan(val):
                row[key] = ''
            else:
                row[key] = f'{val:.6g}'
        csv_rows.append(row)

    fieldnames = ['aug_id', 'source'] + [k for k in output_arrays if k != 'params']
    with open(args.summary, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    n_valid = sum(1 for r in csv_rows
                  if not any(v == '' for k, v in r.items()
                             if k not in ('aug_id', 'source')))
    n_nan = total_samples - n_valid
    print(f'  有效样本: {n_valid}  |  含 NaN: {n_nan}')
    print(f'CSV 已保存: {args.summary}')

    # ---- 下游使用说明 ----
    print(f'\n===== 下游脚本调用 ====')
    print(f'将训练脚本的数据路径改为:')
    print(f'  data = np.load("{args.output}")')
    print(f'  # 或通过命令行参数:')
    print(f'  python src/train_cnn.py --data {args.output}')
    print(f'  python src/diagnose.py   # 需手动修改 data = np.load(...)')


if __name__ == '__main__':
    main()

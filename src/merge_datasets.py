#!/usr/bin/env python3
"""
数据集合并工具：合并多个 npz 数据集 → 输出合并打乱后的数据集

功能:
  1. 加载两个 npz 文件，验证结构一致性
  2. 检查每个数据集内部是否存在参数组合完全相同的重复样本
  3. 合并并随机打乱所有样本
  4. 输出 dataset_merged.npz 和 dataset_merged_summary.csv

用法:
  python src/merge_datasets.py
"""

import argparse
import csv
import os
import sys

import numpy as np

# 输入输出路径（相对于项目根目录）
DEFAULT_INPUTS = [
    'mpdata/dataset_merged.npz',
    'mpdata/dataset_0610.npz',
]
DEFAULT_OUTPUT = 'mpdata/dataset_merged2.npz'
DEFAULT_SEED = 42


def check_duplicates(params: np.ndarray, label: str = 'dataset') -> None:
    """
    检查参数矩阵中是否存在完全相同的行（重复参数组合）。

    参数:
        params: (N, D) 参数矩阵
        label:  数据集标识（用于输出信息）
    """
    print(f'\n===== {label} 内部重复检查 =====')
    print(f'  样本数: {params.shape[0]}, 维度: {params.shape[1]}')

    _, inverse, counts = np.unique(params, axis=0,
                                   return_inverse=True,
                                   return_counts=True)
    dup_groups = np.where(counts > 1)[0]
    n_unique = len(counts)

    if len(dup_groups) == 0:
        print(f'  [OK] 未发现重复参数组合（{n_unique} 个唯一行 = 总样本数 {params.shape[0]}）')
        return

    # 定位每个重复组中的原始索引
    dup_info = []
    for group_id in dup_groups:
        indices = np.where(inverse == group_id)[0]
        dup_info.append((group_id, indices))
        print(f'  [WARN] 重复组: {len(indices)} 个样本参数完全相同')
        print(f'     索引: {list(indices)}')
        print(f'     参数: {params[indices[0], :6]}... (前6值)')

    print(f'\n  总结: {n_unique} 个唯一行, {len(dup_groups)} 组重复 '
          f'(共 {sum(c - 1 for c in counts[dup_groups])} 个多余样本)')


def merge_datasets(input_paths, output_path, seed=42):
    """合并多个 npz 数据集并输出。"""
    rng = np.random.default_rng(seed)

    # ---- Step 1: 加载并验证 ----
    print('===== Step 1: 加载数据集 =====')
    all_data = {}
    for path in input_paths:
        if not os.path.exists(path):
            print(f'[错误] 文件不存在: {path}')
            sys.exit(1)
        data = np.load(path)
        print(f'  {path}:')
        for k in data.keys():
            print(f'    {k}: shape={data[k].shape}, dtype={data[k].dtype}, '
                  f'NaN={np.isnan(data[k]).sum()}')
        all_data[path] = data

    # 验证 keys 一致性
    ref_keys = list(all_data[input_paths[0]].keys())
    for path in input_paths[1:]:
        if list(all_data[path].keys()) != ref_keys:
            print(f'[错误] keys 不一致: {ref_keys} vs {list(all_data[path].keys())}')
            sys.exit(1)

    # ---- Step 2: 检查各数据集内部重复 ----
    for path in input_paths:
        check_duplicates(all_data[path]['params'], label=os.path.basename(path))

    # ---- Step 3: 合并 ----
    print(f'\n===== Step 3: 合并数组 =====')
    merged = {}
    for key in ref_keys:
        arrays = [all_data[p][key] for p in input_paths]
        merged[key] = np.concatenate(arrays, axis=0)
        print(f'  {key}: {[a.shape[0] for a in arrays]} → {merged[key].shape}')

    total_samples = merged[ref_keys[0]].shape[0]
    print(f'\n  合并后总样本数: {total_samples}')

    # ---- Step 4: 随机打乱 ----
    print(f'\n===== Step 4: 随机打乱 (seed={seed}) =====')
    shuffle_idx = rng.permutation(total_samples)
    for key in ref_keys:
        merged[key] = merged[key][shuffle_idx]
    print(f'  打乱完成，{total_samples} 个样本')

    # ---- Step 5: 保存 npz ----
    print(f'\n===== Step 5: 保存 {output_path} =====')
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    np.savez(output_path, **merged)
    for k, v in merged.items():
        print(f'  {k}: {v.shape}  dtype={v.dtype}')

    # ---- Step 6: 生成 CSV 汇总 ----
    csv_path = os.path.splitext(output_path)[0] + '_summary.csv'
    print(f'\n===== Step 6: 生成 CSV 汇总: {csv_path} =====')

    csv_rows = []
    for i in range(total_samples):
        row = {'sample_id': i}
        for key in ref_keys:
            if key == 'params':
                continue
            val = merged[key][i]
            if np.isnan(val):
                row[key] = ''
            else:
                row[key] = val
        csv_rows.append(row)

    # 映射到旧 CSV 兼容的列名
    col_mapping = {
        'sample_id': 'sample_id',
        'E_eff': 'E_eff/GPa',
        'poisson': 'poisson',
        'mass': 'mass/t',
        'strain_energy': 'strain_energy/J',
    }

    with open(csv_path, 'w', newline='') as f:
        fieldnames = [col_mapping[k] for k in col_mapping]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in csv_rows:
            writer.writerow({col_mapping[k]: r[k] for k in col_mapping})

    n_valid = sum(1 for r in csv_rows
                  if not any(v == '' for k, v in r.items()
                             if k != 'sample_id'))
    n_nan = total_samples - n_valid
    print(f'  有效样本: {n_valid}  |  含 NaN: {n_nan}')
    print(f'  CSV 已保存: {csv_path}')

    # ---- 使用说明 ----
    print(f'\n===== 完成 =====')
    print(f'合并数据集: {output_path}')
    print(f'下游调用:')
    print(f'  data = np.load("{output_path}")')
    print(f'  python src/train_cnn.py --data {output_path}')


def main():
    parser = argparse.ArgumentParser(
        description='合并多个 npz 数据集并随机打乱')
    parser.add_argument('--inputs', nargs='+', default=None,
                        help=f'输入文件列表 (默认: {DEFAULT_INPUTS})')
    parser.add_argument('--output', default=DEFAULT_OUTPUT,
                        help=f'输出路径 (默认: {DEFAULT_OUTPUT})')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help=f'随机种子 (默认: {DEFAULT_SEED})')
    args = parser.parse_args()

    inputs = args.inputs if args.inputs else DEFAULT_INPUTS
    # 如果输入是相对路径，相对于项目根目录
    work_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    resolved_inputs = []
    for p in inputs:
        full = os.path.join(work_dir, p) if not os.path.isabs(p) else p
        resolved_inputs.append(full)
    output = os.path.join(work_dir, args.output) if not os.path.isabs(args.output) else args.output

    merge_datasets(resolved_inputs, output, seed=args.seed)


if __name__ == '__main__':
    main()

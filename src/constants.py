#!/usr/bin/env python3
"""反向设计 / 训练共享常量（单一真相源）。

训练侧（train_cnn.py）与反向设计侧（surrogate.py / inverse_design.py）都从这里
import 归一化约定、参数布局与目标顺序，避免两处各写一份导致漂移。
"""

import os

# ---- 网格与参数布局 ----
GRID = 7
N_CELLS = GRID * GRID                 # 49
# 决策向量 / dataset['params'] 布局: [tt_0..tt_48 | rr_0..rr_48]，行主序 7×7 展平
N_PARAMS = 2 * N_CELLS                # 98

# ---- 目标顺序（固定，全流程一致）----
# 与反向设计目标 (E*, ν*, U*) 一一对应
TARGET_KEYS = ['E_eff', 'poisson', 'strain_energy']

# ---- 决策变量物理范围 ----
TT_SET = (0.4, 1.2)                   # 离散壁厚（二值）
TT_THR = sum(TT_SET) / 2              # 0.8，Repair 吸附阈值
RR_LO, RR_HI = 2.0, 3.0              # 半径连续范围

# ---- 输入归一化约定（必须与 train_cnn.load_data 完全一致）----
#   tt_norm = tt / TT_DIV
#   rr_norm = (rr - RR_SUB) / RR_DIV
X_NORM = {'tt_div': 1.2, 'rr_sub': 2.0, 'rr_div': 1.0}

# ---- 训练划分（用于在 checkpoint 缺 mean/std 时复算反标准化统计量）----
DATASET = 'dataset_clean.npz'
VAL_SPLIT = 0.2
SPLIT_SEED = 42

# ---- 每目标专属代理的默认 checkpoint（仓库根目录）----
DEFAULT_CKPTS = {
    'E_eff':         'cnn_E_eff.pt',
    'poisson':       'cnn_poisson.pt',
    'strain_energy': 'cnn_strain_energy.pt',
}


def find_file(name, extra_dirs=('.', 'mpdata', '..', os.path.join('..', 'mpdata'))):
    """在常见位置解析文件路径（脚本可能从仓库根或 src/ 启动）。找不到则原样返回。"""
    if os.path.isabs(name) and os.path.exists(name):
        return name
    here = os.path.dirname(os.path.abspath(__file__))
    search = list(extra_dirs) + [here, os.path.join(here, '..'),
                                 os.path.join(here, '..', 'mpdata')]
    for d in search:
        cand = os.path.join(d, name)
        if os.path.exists(cand):
            return cand
    return name

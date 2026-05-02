# -*- coding: utf-8 -*-
# 完整运行 n 个算例的建模、分析与后处理
# Abaqus 2024 / Python 3.10.5

import sys
import os

try:
    _src = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _src = os.path.abspath('.')
# 检测是否在项目根目录运行（src/ 子目录存在）
_src_src = os.path.join(_src, 'src')
if os.path.isdir(_src_src):
    _src = _src_src
if _src not in sys.path:
    sys.path.insert(0, _src)

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import *
import time
import numpy as np
from modeling import *
from simulation_core import run_simulation

# 胞元参数
x_number = 11
y_number = 11
l = 10
h = 20

# 待测试的网格尺寸列表
sizes = [7, 9, 11]
timing_results = []

# 随机算例次数
n = 1

total_start = time.time()

for size in sizes:
    x_number = size
    y_number = size
    size_start = time.time()

    for count in range(n):
        rr = np.random.rand(x_number, y_number) + 2       # 半径范围 2-3
        tt = np.random.choice([1, 2], size=(x_number, y_number))  # 厚度 1mm 或 2mm
        sample_id = f'{size}x{size}-{count}'

        result = run_simulation(rr, tt, sample_id,
                                x_number=x_number, y_number=y_number, l=l, h=h,
                                save_cae=True)

        if 'E_eff_GPa' in result:
            print(f'[{sample_id}] E_eff = {result["E_eff_GPa"]:.4f} GPa, '
                  f'Poisson = {result["poisson"]:.4f}, '
                  f'Mass = {result["mass"]:.4f} t'
                  f'Strain_energy = {result["strain_energy"]:.4f} J')
        else:
            print(f'[{sample_id}] 仿真完成，后处理未执行，Mass = {result["mass"]:.4f} t')

    size_elapsed = time.time() - size_start
    timing_results.append((size, size_elapsed))
    print(f'\n===== Size {size}x{size} completed in {size_elapsed:.1f} s ({size_elapsed/60:.2f} min) =====\n')

total_elapsed = time.time() - total_start
print('\n' + '=' * 50)
print('         计时汇总')
print('=' * 50)
for size, elapsed in timing_results:
    print(f'  {size:2d}x{size:2d}:  {elapsed:8.1f} s  ({elapsed/60:6.2f} min)')
print('-' * 50)
if len(timing_results) >= 2:
    base_time = timing_results[-1][1]  # 11x11
    for size, elapsed in timing_results[:-1]:
        ratio = base_time / elapsed if elapsed > 0 else float('inf')
        print(f'  {timing_results[-1][0]}x{timing_results[-1][0]} 比 {size}x{size} 快:  {ratio:.1f} 倍')
print('=' * 50)
print(f'总耗时: {total_elapsed:.1f} s ({total_elapsed/60:.2f} min)')

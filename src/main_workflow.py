# -*- coding: utf-8 -*-
# 完整运行 n 个算例的建模、分析与后处理
# Abaqus 2024 / Python 3.10.5

import sys
import os

try:
    _src = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _src = os.path.abspath('.')
if _src not in sys.path:
    sys.path.insert(0, _src)

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import *
import numpy as np
from modeling import *
from simulation_core import run_simulation

# 胞元参数
x_number = 11
y_number = 11
l = 10
h = 20

# 随机算例次数
n = 1

for count in range(n):
    rr = np.random.rand(x_number, y_number) + 2       # 半径范围 2-3
    tt = np.random.choice([1, 2], size=(x_number, y_number))  # 厚度 1mm 或 2mm

    result = run_simulation(rr, tt, count,
                            x_number=x_number, y_number=y_number, l=l, h=h,
                            save_cae=True)

    if 'E_eff_GPa' in result:
        print(f'[{count}] E_eff = {result["E_eff_GPa"]:.4f} GPa, '
              f'Poisson = {result["poisson"]:.4f}, '
              f'Mass = {result["mass"]:.4f} t')
    else:
        print(f'[{count}] 仿真完成，后处理未执行，Mass = {result["mass"]:.4f} t')

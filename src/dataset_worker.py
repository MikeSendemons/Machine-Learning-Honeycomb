# -*- coding: utf-8 -*-
# Abaqus 工作脚本 — 运行单个样本的仿真并保存结果
# 由 run_dataset.py 启动，参数通过 JSON 配置文件传递
#
# 用法:
#   abaqus cae noGUI=dataset_worker.py -- <job_config.json>

import sys
import os
import json
import numpy as np

# 确保 src/ 在模块搜索路径中
_src = os.path.dirname(os.path.abspath(__file__))
if _src not in sys.path:
    sys.path.insert(0, _src)

# 从配置文件读取参数
if len(sys.argv) < 2:
    print('用法: abaqus cae noGUI=dataset_worker.py -- <config.json>')
    sys.exit(1)

# 找到最后一个非 Abaqus 参数的路径参数
config_path = None
for a in reversed(sys.argv):
    if a.endswith('.json') and os.path.exists(a):
        config_path = a
        break

if config_path is None:
    print(f'未找到配置文件，sys.argv = {sys.argv}')
    sys.exit(1)

with open(config_path) as f:
    cfg = json.load(f)

sample_id = cfg['sample_id']
param_file = cfg['param_file']
results_dir = cfg['results_dir']
memory_pct = cfg.get('memory_pct', 30)
num_cpus = cfg.get('num_cpus', 8)
scratch_dir = cfg.get('scratch_dir', None)
x_number = cfg.get('x_number', 7)
y_number = cfg.get('y_number', 7)

# 加载参数
params = np.load(param_file)

# 验证参数维度
n_dims = params.shape[1]
n_cells = n_dims // 2
assert n_cells == x_number * y_number, \
    f'参数维度 {n_dims} 不匹配 {x_number}x{y_number} 胞元 ({n_cells})'

tt_flat = params[sample_id, :n_cells]
rr_flat = params[sample_id, n_cells:]

tt = tt_flat.reshape(x_number, y_number)
rr = rr_flat.reshape(x_number, y_number)

# 确保结果目录存在
os.makedirs(results_dir, exist_ok=True)

result_file = os.path.join(results_dir, f'{sample_id}.json')

# 如果结果已存在则跳过
if os.path.exists(result_file):
    print(f'[{sample_id}] 结果已存在，跳过')
    sys.exit(0)

print(f'[{sample_id}] 开始仿真...')

# 导入仿真核心（需在 Abaqus 环境中）
from simulation_core import run_simulation

result = run_simulation(rr, tt, sample_id,
                        x_number=x_number, y_number=y_number,
                        l=10, h=20, memory_pct=memory_pct,
                        num_cpus=num_cpus, scratch_dir=scratch_dir,
                        save_cae=False)

# 保存结果
with open(result_file, 'w') as f:
    json.dump(result, f)

print(f'[{sample_id}] 完成: {json.dumps(result, ensure_ascii=False)}')
sys.exit(0)

# Chiral Honeycomb FEA Simulation

基于 Abaqus Python 3.10 的手性蜂窝结构有限元分析脚本。自动完成随机手性胞元建模、显式动力学压缩仿真与力学性能计算，支持批量数据集生成。

## 项目结构

```
├── src/                          # Python 源码
│   ├── modeling.py               #   几何生成模块（单胞元 / 网格组装）
│   ├── simulation_core.py        #   Abaqus 仿真核心函数
│   ├── main_workflow.py          #   单算例入口（Abaqus 环境运行）
│   ├── dataset_worker.py         #   数据集 worker（Abaqus 环境运行）
│   ├── run_dataset.py            #   数据集生成管理器（系统 Python 运行）
│   ├── generate_dxf.py           #   DXF 导出工具
│   └── generate_stl.py           #   STL 导出工具（3D 打印）
├── dataset_results/              # 仿真结果（自动生成）
├── work_temp/                    # Python 2.7 旧版脚本备份
├── CLAUDE.md
└── README.md
```

## 使用方法

### 单次仿真

```bash
abaqus cae noGUI=src/main_workflow.py
```

或在 Abaqus CAE 图形界面中通过 File → Run Script 运行。

### 数据集生成（神经网络训练用）

```bash
# 生成 2000 个样本, 4 进程并行
python src/run_dataset.py

# 自定义样本数和并行数
python src/run_dataset.py --samples 2000 --workers 6

# 增量追加：已有 2000 个，再追加 2000 个（参数自动补充，跳过已有结果）
python src/run_dataset.py --samples 4000

# 重新采样：清除所有历史数据，从头生成
python src/run_dataset.py --fresh --samples 5000

# 中断后恢复（跳过已完成样本）
python src/run_dataset.py --resume

# 重试失败的样本
python src/run_dataset.py --retry-failed

# 仅查看当前进度
python src/run_dataset.py --status

# 仅汇总结果为 CSV（不运行仿真）
python src/run_dataset.py --summary-only
```

### DXF 导出

```bash
python src/generate_dxf.py                          # 随机参数
python src/generate_dxf.py --seed 42 --output out.dxf  # 固定种子
```

### STL 导出（3D 打印）

```bash
# 统一壁厚 1.2mm，默认 11×11 胞元
python src/generate_stl.py --wall 1.2

# 自定义参数
python src/generate_stl.py --wall 1.2 --seed 42 --output model.stl --x-number 5 --y-number 5
```

输出为 STL 格式（三角网格），可直接导入切片软件进行 3D 打印。

## 核心参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `l` | 10 | 胞元边长 |
| `h` | 20 | 拉伸高度 |
| `x_number` | 11 | X 方向胞元个数 |
| `y_number` | 11 | Y 方向胞元个数 |

## 随机参数（Sobol 低差异序列采样）

- `rr` — 半径矩阵，每个胞元半径在 **2~3** 范围内均匀随机
- `tt` — 厚度矩阵，每个胞元壳厚度随机取 **0.4mm 或 1.2mm**

N 个样本覆盖 242 维参数空间（121 个胞元 × 2 参数），采用 Sobol 低差异序列保证均匀覆盖。支持增量扩展——使用同一随机种子可分批次追加生成样本，不影响已有数据。

## 工作流程

1. 生成随机半径矩阵 `rr` 和厚度矩阵 `tt`
2. 调用 `modeling.assemble_cells()` 建立全局几何
3. 在 Abaqus 中绘制草图、拉伸为 3D 壳单元部件
4. 逐胞元赋予壳截面属性（不同厚度）
5. 设置位移边界条件（左端固定、右端 U1=-10 压缩）、摩擦接触
6. 划分 S4R/S3R 壳网格，提交并行作业（4 线程）
7. 从 ODB 历史输出计算等效杨氏模量 `E_eff`、泊松比和结构质量

## 数据集输出

### 主要输出（供下游使用）

```python
import numpy as np
data = np.load('dataset.npz')
X = data['params']    # (N, 242) 输入参数
y = data['E_eff']     # (N,)     等效杨氏模量 (GPa)
```

`dataset.npz` 包含 4 个数组，缺失值均为 NaN：

| 键名 | 形状 | 说明 |
|------|------|------|
| `params` | (N, 242) | 输入参数，前 121 列 tt，后 121 列 rr |
| `E_eff` | (N,) | 等效杨氏模量 (GPa) |
| `poisson` | (N,) | 泊松比 |
| `mass` | (N,) | 结构质量 (t) |

也可直接调用加载函数：

```python
from src.run_dataset import load_dataset
data = load_dataset()
X = data['params']
```

### 中间文件（内部使用）

- `dataset_params.npy` — Sobol 参数矩阵
- `dataset_results/{id}.json` — 每个样本的原始结果（断点恢复用）
- `dataset_summary.csv` — 可读汇总表

## 断点恢复机制

每个样本的结果独立保存为 `dataset_results/{id}.json`。中断后重新运行：

- `--resume` 会扫描已有结果文件，自动跳过已完成样本
- 支持反复中断恢复，适合长时间计算
- `--retry-failed` 会清除失败标记并重新调度

## 环境要求

- Abaqus 2024
- Python 3.10.5（Abaqus 内置）
- Python 3.10+（运行 `run_dataset.py` 和 `generate_dxf.py` 需要）
- numpy, ezdxf, numpy-stl

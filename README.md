# Chiral Honeycomb FEA Simulation

基于 Abaqus Python 3.10 的手性蜂窝结构有限元分析脚本。自动完成随机手性胞元建模、显式动力学压缩仿真与力学性能计算，支持批量数据集生成。

## 项目结构

```
├── src/                          # Python 源码
│   ├── modeling.py               #   几何生成模块（单胞元 / 网格组装）
│   ├── simulation_core.py        #   Abaqus 仿真核心函数
│   ├── dataset_worker.py         #   数据集 worker（Abaqus 环境运行）
│   ├── run_dataset.py            #   数据集生成管理器（系统 Python 运行）
│   ├── main_workflow.py          #   单算例基准测试（Abaqus 环境运行）
│   ├── generate_dxf.py           #   DXF 导出工具
│   ├── generate_stl.py           #   STL 导出工具（3D 打印）
│   ├── train_cnn.py              #   CNN 代理模型训练（每力学量一专属网络）
│   ├── diagnose.py               #   模型诊断（规模/数据量对比）
│   ├── constants.py              #   训练/反向设计共享常量（单一真相源）
│   ├── surrogate.py              #   代理封装（物理量进 → 物理量出，供反向设计）
│   ├── inverse_design.py         #   反向设计：CNN 代理 + NSGA-II 三目标优化
│   └── verify_design.py          #   反向设计闭环校核（Abaqus 环境运行）
├── mpdata/                       # 数据集输出（示例）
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
# 生成 2000 个样本，使用默认配置（4 进程，每进程 8 线程）
python src/run_dataset.py

# 服务器高并发模式（50 进程 × 4 线程，RAM 盘暂存）
python src/run_dataset.py --server

# 自定义参数
python src/run_dataset.py --samples 2000 --workers 6 --cpu 4

# 增量追加：已有 2000 个，再追加 2000 个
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
# 统一壁厚 1.2mm，默认 7×7 胞元
python src/generate_stl.py --wall 1.2

# 自定义参数
python src/generate_stl.py --wall 1.2 --seed 42 --output model.stl --x-number 5 --y-number 5
```

输出为 STL 格式（三角网格），可直接导入切片软件进行 3D 打印。

### CNN 代理模型训练

用数据集训练卷积神经网络，预测力学性能（当前目标：**应变能**）。

```bash
# 默认训练（CNN，~2000 参数，应变能目标）
python src/train_cnn.py --data mpdata/dataset.npz

# MLP 对比
python src/train_cnn.py --mlp --data mpdata/dataset.npz --output mlp_model.pt

# 模型诊断（规模 vs 数据量）
python src/diagnose.py
```

当前最优模型：

| 项目 | 值 |
|------|-----|
| 架构 | 2 层 Conv2d + GAP + Linear |
| 参数量 | 2,019 |
| 输入 | (7, 7, 2) — 49 胞元 × (tt, rr) |
| 输出 | 应变能 (J) |
| 验证 R² | 0.797 |
| 验证 MAE | 2.99 J |

不同参数规模对比（1600 训练 / 399 验证，纯 CNN，无正则化）：

| 参数量 | R² | MAE (J) |
|--------|-----|-----|
| 419 | 0.742 | 3.67 |
| **2,019** | **0.797** | **2.99** |
| 5,993 | 0.854 | 2.15 |

MLP（98→4→1, 401 参数）R²=0.670，CNN 的空间卷积结构显著优于展平 MLP。

### 反向设计（给定性能 → 反求胞元参数）

在已训练的代理之上，用 **NSGA-II 三目标优化**反求满足目标力学性能 `(E*, ν*, U*)`
的胞元参数场。代理作适应度引擎（每次评价仅一次前向传播），进化阶段不调用 Abaqus，
仅最终选解回代仿真校核。方法与流程详见 [`plans/inverse_design_反向设计模块文档.md`](plans/inverse_design_反向设计模块文档.md)。

> 说明：文档原设想单个 MIMO 三输出网络；本仓库已演进为**每力学量一专属网络**
> （精度更优），故 `surrogate.py` 直接包裹现有三个 checkpoint
> （`cnn_E_eff.pt` / `cnn_poisson.pt` / `cnn_strain_energy.pt`）对外提供统一
> `predict → (M,3)`，无需重训。若将来改回 MIMO，传 `--model cnn_mimo.pt` 即可无缝切换。

**运行环境：torch / pymoo 只装在 pytorch 虚拟环境里，须用该环境的解释器，不能用系统默认 `python`。**
本机为 `E:\anaconda3\envs\pytorch\python.exe`（或先 `conda activate pytorch` 再用 `python`）。
依赖一次性安装：`E:\anaconda3\envs\pytorch\python.exe -m pip install "pymoo>=0.6"`

反求：目标 E=1.77e-6 GPa, ν=-0.27, U=41 J，各 5% 容差，ν 单独给权。
**PowerShell 用户注意：命令须写在一行**（PowerShell 不支持 `\` 续行，多行请用反引号 `` ` ``）。

```powershell
& "E:\anaconda3\envs\pytorch\python.exe" src/inverse_design.py --target-E 1.77e-6 --target-nu -0.27 --target-U 41 --tol 0.05 0.05 0.05 --mode full --pop 120 --gen 300 --weights 0.25 0.5 0.25 --out designs
```

已 `conda activate pytorch` 时可简写为 `python ...`。bash / 同等多行写法：

```bash
"E:/anaconda3/envs/pytorch/python.exe" src/inverse_design.py \
  --target-E 1.77e-6 --target-nu -0.27 --target-U 41 \
  --tol 0.05 0.05 0.05 --mode full \
  --pop 120 --gen 300 --weights 0.25 0.5 0.25 \
  --out designs/
```

- 决策变量参数化：`--mode full`(98 维, 默认) / `grouped`(同心环分组) / `uniform`(全场同参)
- 混合目标：`--objectives match match max`（如最大化应变能吸收）

闭环校核（**Abaqus 2021 / Python 2.7** 内核环境）：回代 FEM 复算真实 `E/ν/U` 并与代理预测对比、判定是否落入容差。`verify_design.py` 自包含（不依赖 simulation_core/torch/pymoo），结果同时写入 `designs/verify_result.json`。

方式一 —— 命令行批处理（需本机 FlexNet 许可证服务可用）：

```bat
"C:\SIMULIA\Commands\abq2021.bat" cae noGUI=src/verify_design.py -- designs/selected_params.npy
```

方式二 —— **GUI 手动运行**（许可证只在交互式可用时用这个）：
打开 Abaqus/CAE → `File → Run Script...` → 选择 `src/verify_design.py`。
GUI 下无 `-- 参数`，脚本自动读取 `RUN_CONFIG['params_path']`（默认 `designs/selected_params.npy`）；
若 `__file__` 未定义，脚本用顶部 `PROJECT_ROOT` 兜底定位仓库。
注意：脚本会 `Mdb()` 新建模型，会清空当前 CAE 中未保存的工作。

产物写入 `designs/`：`pareto.csv`（完整前沿）、`selected_params.npy`（选中设计的 98 维
参数，物理单位，可直接喂 FEM）、`selected_report.json`（目标/容差/预测/可达域）、
`pareto.png`（ν–E、ν–U 投影 + 容差盒 + 选中解）。

## 核心参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `l` | 10 | 胞元边长 (mm) |
| `h` | 20 | 拉伸高度 (mm) |
| `x_number` | 7 | X 方向胞元个数 |
| `y_number` | 7 | Y 方向胞元个数 |

### 并行配置 (`run_dataset.py`)

| 参数 | 默认 | `--server` | 说明 |
|------|------|------------|------|
| `MAX_WORKERS` | 4 | 50 | 并行 Abaqus 进程数 |
| `NUM_CPUS` | 8 | 4 | 每进程线程数（THREADS 模式） |
| `MEMORY_PCT` | 30 | 1.5 | 每进程内存上限（% 系统 RAM） |
| `SCRATCH_DIR` | None | `R:/abaqus_scratch` | RAM 盘暂存目录 |

`--server` 预设针对 128 核 / 256 线程 / 1TB RAM / 100GB RAM 盘优化：50×4=200 线程 (78%)，50×1.5%×1TB=750GB 内存 (75%)。单独 `--workers` / `--cpu` / `--memory` / `--scratch` 可覆盖预设值。

## 随机参数（Sobol 低差异序列采样）

- `rr` — 半径矩阵，每个胞元半径在 **2~3** 范围内均匀随机
- `tt` — 厚度矩阵，每个胞元壳厚度随机取 **0.4mm 或 1.2mm**

N 个样本覆盖 98 维参数空间（7×7=49 个胞元 × 2 参数），采用 Sobol 低差异序列保证均匀覆盖。支持增量扩展——使用同一随机种子可分批次追加生成样本，不影响已有数据。

## 工作流程

1. 生成随机半径矩阵 `rr` 和厚度矩阵 `tt`
2. 调用 `modeling.assemble_cells()` 建立全局几何
3. 在 Abaqus 中绘制草图、拉伸为 3D 壳单元部件
4. 逐胞元赋予壳截面属性（不同厚度）
5. 设置位移边界条件（左端固定、右端 U1=-10 压缩）、摩擦接触
6. 划分 S4R/S3R 壳网格，提交并行作业（线程数可配置）
7. 从 ODB 历史输出计算等效杨氏模量、泊松比、结构质量和应变能

## 数据集输出

### 主要输出（供下游使用）

```python
import numpy as np
data = np.load('dataset.npz')
X = data['params']    # (N, 98) 输入参数
y = data['E_eff']     # (N,)     等效杨氏模量 (GPa)
```

`dataset.npz` 包含 5 个数组，缺失值均为 NaN：

| 键名 | 形状 | 说明 |
|------|------|------|
| `params` | (N, 98) | 输入参数，前 49 列 tt (0.4/1.2)，后 49 列 rr [2,3) |
| `E_eff` | (N,) | 等效杨氏模量 (GPa) |
| `poisson` | (N,) | 泊松比 |
| `mass` | (N,) | 结构质量 (t) |
| `strain_energy` | (N,) | 总应变能 (J) |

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

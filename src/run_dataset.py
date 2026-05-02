#!/usr/bin/env python3
"""
数据集生成管理器 — 用于神经网络训练数据制备

功能:
  1. Sobol 低差异序列采样生成 rr [2,3] 和 tt {0.4,1.2} 参数矩阵
  2. 并行调度 Abaqus 工作进程，支持单机多核并发
  3. 断点恢复 — 中断后重新运行会自动跳过已完成样本
  4. 支持增量扩展 — 用同一随机种子可追加生成新样本，不影响已有数据

用法:
  python run_dataset.py                      # 使用默认配置
  python run_dataset.py --server             # 服务器预设 (128核/1TB/RAM盘)
  python run_dataset.py --samples 5000       # 自定义样本量
  python run_dataset.py --workers 6          # 自定义并行数
  python run_dataset.py --resume             # 仅恢复中断任务（不重新生成参数）

输出接口:
  dataset.npz            # ML 友好格式，np.load() 直接加载
                         #   params  (N, 242)  输入参数
                         #   E_eff   (N,)       等效杨氏模量 (GPa)
                         #   poisson (N,)       泊松比
                         #   mass    (N,)       结构质量 (t)
  dataset_summary.csv    # 人类可读汇总表
  dataset_results/*.json # 每个样本的原始结果（内部断点恢复用）

下游调用:
  from run_dataset import load_dataset
  data = load_dataset()
  X, y = data['params'], data['E_eff']
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import qmc

# ============================================================
# 配置
# ============================================================
CONFIG = {
    'N_SAMPLES': 2000,
    'MAX_WORKERS': 4,
    'MEMORY_PCT': 30,
    'NUM_CPUS': 8,
    'SCRATCH_DIR': None,     # RAM 盘路径，如 'R:/abaqus_scratch'
    'X_NUMBER': 7,
    'Y_NUMBER': 7,
    'L': 10,
    'H': 20,
    'WORK_DIR': os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'PARAM_FILE': 'dataset_params.npy',
    'RESULTS_DIR': 'dataset_results',
    'SUMMARY_FILE': 'dataset_summary.csv',
    'NPZ_FILE': 'dataset.npz',
    'WORKER_SCRIPT': 'src/dataset_worker.py',
    'ABAQUS_CMD': 'abaqus',
    'TIMEOUT_S': 7200,
    'SOBOL_SEED': 42,
}

# 服务器预设 — 128 核 / 1TB 内存 / 100GB RAM 盘 (R:)
SERVER_PRESET = {
    'MAX_WORKERS': 50,
    'MEMORY_PCT': 1.5,
    'NUM_CPUS': 4,
    'SCRATCH_DIR': 'R:/abaqus_scratch',
}
# ============================================================
# 输出字段名常量 — 下游代码通过此接口访问
# ============================================================
# .npz 中的键名
PARAMS_KEY = 'params'      # (N, 242) 输入参数
EFF_KEY = 'E_eff'          # (N,) 等效杨氏模量 (GPa)
POISSON_KEY = 'poisson'    # (N,) 泊松比
MASS_KEY = 'mass'          # (N,) 结构质量 (t)
STRAIN_ENERGY_KEY = 'strain_energy' # (N,) 总应变能 (J)

# 仿真结果字典的键名（与 simulation_core.py 返回值一致）
_RESULT_KEYS = {
    'E_eff_GPa': EFF_KEY,
    'poisson': POISSON_KEY,
    'mass': MASS_KEY,
    'strain_energy':STRAIN_ENERGY_KEY
}


def sobol_sampling(n_samples, n_dims, seed=42):
    """
    Sobol 低差异序列采样，返回 [0, 1)^(n_samples × n_dims)。

    支持增量扩展 — 用一个 sampler 连续调用 random() 追加样本：
      sampler = qmc.Sobol(d=n_dims, seed=42, scramble=True)
      batch1 = sampler.random(5000)
      batch2 = sampler.random(2000)  # 继续追加

    注意：样本数无须为 2 的幂（scipy >= 1.10），低差异性质仍保持。
    """
    sampler = qmc.Sobol(d=n_dims, seed=seed, scramble=True)
    return sampler.random(n=n_samples)


def generate_parameters(cfg):
    """生成 Sobol 参数矩阵，支持增量追加。"""
    n_cells = cfg['X_NUMBER'] * cfg['Y_NUMBER']
    n_dims = 2 * n_cells  # tt + rr
    path = os.path.join(cfg['WORK_DIR'], cfg['PARAM_FILE'])

    # 检查是否已有参数文件
    existing_n = 0
    if os.path.exists(path):
        existing = np.load(path)
        existing_n = existing.shape[0]
        if existing_n >= cfg['N_SAMPLES']:
            print(f'参数已足够: {existing_n} ≥ {cfg["N_SAMPLES"]}，跳过生成')
            return existing
        print(f'已有 {existing_n} 个样本，追加至 {cfg["N_SAMPLES"]}')

    # 生成 Sobol 序列（从开头生成到目标总数，只取新增部分）
    total = cfg['N_SAMPLES']
    print(f'生成 Sobol 参数: {total} 样本 × {n_dims} 维度')
    raw = sobol_sampling(total, n_dims, seed=cfg['SOBOL_SEED'])

    # tt: 离散 {0.4, 1.2}，  rr: 连续 [2, 3)
    new_raw = raw[existing_n:]
    tt = np.where(new_raw[:, :n_cells] < 0.5, 0.4, 1.2)
    rr = new_raw[:, n_cells:] * 1.0 + 2.0
    new_params = np.column_stack([tt, rr])

    if existing_n > 0:
        params = np.vstack([existing, new_params])
    else:
        params = new_params

    np.save(path, params)
    print(f'参数已保存: {path}  ({params.shape[0]} 样本 × {params.shape[1]} 参数)')
    return params


def get_completed_ids(cfg):
    """扫描结果目录，返回已完成的样本 ID 集合。"""
    results_dir = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'])
    if not os.path.isdir(results_dir):
        return set()
    completed = set()
    for fname in os.listdir(results_dir):
        if fname.endswith('.json'):
            try:
                sid = int(fname[:-5])
                completed.add(sid)
            except ValueError:
                continue
    return completed


def get_failed_ids(cfg):
    """获取标记为失败的样本（结果 JSON 中包含 error 字段）。"""
    results_dir = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'])
    if not os.path.isdir(results_dir):
        return set()
    failed = set()
    for fname in os.listdir(results_dir):
        if fname.endswith('.json'):
            try:
                with open(os.path.join(results_dir, fname)) as f:
                    data = json.load(f)
                if 'error' in data:
                    sid = int(fname[:-5])
                    failed.add(sid)
            except (json.JSONDecodeError, ValueError):
                continue
    return failed


def remove_failed_marker(cfg, sample_id):
    """移除失败的标记文件，允许重新尝试。"""
    path = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'], f'{sample_id}.json')
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            if 'error' in data:
                os.remove(path)
        except (json.JSONDecodeError, IOError):
            pass


def run_worker(cfg, sample_id):
    """启动一个 Abaqus 工作进程处理单个样本。"""
    results_dir = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'])
    os.makedirs(results_dir, exist_ok=True)

    # 若配置了 RAM 盘，为每个作业创建独立子目录作为工作目录
    scratch_dir = cfg.get('SCRATCH_DIR')
    if scratch_dir:
        job_dir = os.path.join(scratch_dir, f'job_{sample_id}')
        os.makedirs(job_dir, exist_ok=True)
    else:
        job_dir = cfg['WORK_DIR']

    # 写配置文件（Abaqus 在 Windows 上无法正确传递命令行参数）
    worker_cfg = {
        'sample_id': sample_id,
        'param_file': os.path.join(cfg['WORK_DIR'], cfg['PARAM_FILE']),
        'results_dir': results_dir,
        'memory_pct': cfg['MEMORY_PCT'],
        'num_cpus': cfg['NUM_CPUS'],
        'scratch_dir': job_dir if scratch_dir else None,
        'x_number': cfg['X_NUMBER'],
        'y_number': cfg['Y_NUMBER'],
    }
    config_path = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'], f'_job_{sample_id}.json')
    with open(config_path, 'w') as f:
        json.dump(worker_cfg, f)

    worker_path = os.path.join(cfg['WORK_DIR'], cfg['WORKER_SCRIPT'])

    # Windows 上 abaqus 是 .bat 文件，需 shell=True 才能找到
    cmd_str = f'{cfg["ABAQUS_CMD"]} cae noGUI={worker_path} -- {config_path}'

    try:
        result = subprocess.run(
            cmd_str,
            cwd=job_dir,
            capture_output=True,
            text=True,
            timeout=cfg['TIMEOUT_S'],
            shell=True,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip() or '未知错误'
            print(f'  [{sample_id}] 进程异常退出 (code={result.returncode}): {stderr}')
            return False
        return True
    except subprocess.TimeoutExpired:
        print(f'  [{sample_id}] 超时 ({cfg["TIMEOUT_S"]}s)，已终止')
        return False
    except FileNotFoundError:
        print(f'[错误] 未找到 Abaqus 命令 "{cfg["ABAQUS_CMD"]}"，请检查环境变量')
        sys.exit(1)
    except Exception as e:
        print(f'  [{sample_id}] 启动失败: {e}')
        return False
    finally:
        # 清理配置文件
        try:
            os.remove(config_path)
        except OSError:
            pass
        # 清理 RAM 盘上的作业目录
        if scratch_dir:
            try:
                import shutil
                shutil.rmtree(job_dir, ignore_errors=True)
            except Exception:
                pass


def build_summary(cfg):
    """
    汇总所有结果文件，输出:
      - dataset.npz:   ML 友好格式，含 params + E_eff + poisson + mass
      - dataset_summary.csv: 人类可读汇总表
    """
    results_dir = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'])
    param_path = os.path.join(cfg['WORK_DIR'], cfg['PARAM_FILE'])
    npz_path = os.path.join(cfg['WORK_DIR'], cfg['NPZ_FILE'])
    csv_path = os.path.join(cfg['WORK_DIR'], cfg['SUMMARY_FILE'])

    # 从参数文件推断样本数，fallback 到配置值
    if os.path.exists(param_path):
        params = np.load(param_path)
        n_total = params.shape[0]
    else:
        n_total = cfg['N_SAMPLES']
        n_params = 2 * cfg['X_NUMBER'] * cfg['Y_NUMBER']
        params = np.full((n_total, n_params), np.nan)

    # 初始化结果数组 (NaN 表示缺失/失败)
    E_eff = np.full(n_total, np.nan)
    poisson = np.full(n_total, np.nan)
    mass_arr = np.full(n_total, np.nan)
    strain_energy = np.full(n_total, np.nan)

    csv_rows = []
    failed_count = 0

    if os.path.isdir(results_dir):
        for fname in os.listdir(results_dir):
            if not fname.endswith('.json'):
                continue
            try:
                sid = int(fname[:-5])
            except ValueError:
                continue
            if sid < 0 or sid >= n_total:
                continue

            fpath = os.path.join(results_dir, fname)
            try:
                with open(fpath) as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                continue

            if 'error' in data:
                failed_count += 1
                continue

            E_eff[sid] = data.get('E_eff_GPa', np.nan)
            poisson[sid] = data.get('poisson', np.nan)
            mass_arr[sid] = data.get('mass', np.nan)
            strain_energy[sid] = data.get('strain_energy', np.nan)

            csv_rows.append((
                sid,
                '' if np.isnan(E_eff[sid]) else E_eff[sid],
                '' if np.isnan(poisson[sid]) else poisson[sid],
                '' if np.isnan(mass_arr[sid]) else mass_arr[sid],
                '' if np.isnan(strain_energy[sid]) else strain_energy[sid],
            ))

    # 保存 .npz — 下游 ML 代码通过 np.load() 加载
    np.savez(npz_path,
             params=params,
             E_eff=E_eff,
             poisson=poisson,
             mass=mass_arr,
             strain_energy=strain_energy)
    print(f'NPZ 已保存: {npz_path}')

    # 保存 .csv — 人类可读
    csv_rows.sort(key=lambda r: r[0])
    with open(csv_path, 'w', newline='') as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'E_eff/GPa', 'poisson', 'mass/t', 'strain_energy/J'])
        writer.writerows(csv_rows)

    n_ok = len(csv_rows)
    print(f'CSV 已保存: {csv_path}')
    print(f'  成功: {n_ok}/{n_total}  |  失败/缺失: {n_total - n_ok}')

    # 清理失败标记
    results_dir_abs = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'])
    if os.path.isdir(results_dir_abs):
        for fname in os.listdir(results_dir_abs):
            if not fname.endswith('.json'):
                continue
            try:
                with open(os.path.join(results_dir_abs, fname)) as f:
                    data = json.load(f)
                if 'error' in data:
                    os.remove(os.path.join(results_dir_abs, fname))
            except (json.JSONDecodeError, IOError):
                pass

    print(f'输出接口: np.load("{npz_path}")  →  dict 含 params, E_eff, poisson, mass')


def load_dataset(work_dir=None):
    """
    加载已生成的数据集，返回类似 dict 的 npz 对象。

    参数:
        work_dir: 项目目录（默认自动检测）

    返回:
        npz 对象，可通过键名访问:
          data['params']   (N, 242)   输入参数 (tt 在前 121 列, rr 在后 121 列)
          data['E_eff']    (N,)       等效杨氏模量 (GPa)，缺失为 NaN
          data['poisson']  (N,)       泊松比，缺失为 NaN
          data['mass']     (N,)       结构质量 (t)，缺失为 NaN

    示例:
        data = load_dataset()
        X = data['params']                  # 输入
        y = data['E_eff']                   # 回归目标
        mask = ~np.isnan(y)                  # 过滤无效样本
        X, y = X[mask], y[mask]
    """
    if work_dir is None:
        # 默认指向项目根目录（src/ 的父目录）
        work_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    npz_path = os.path.join(work_dir, CONFIG['NPZ_FILE'])
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f'数据集文件不存在: {npz_path}\n'
            f'请先运行 python run_dataset.py 生成数据。'
        )
    return np.load(npz_path)


def print_status(cfg):
    """打印当前数据集进度状态。"""
    completed = get_completed_ids(cfg)
    failed = get_failed_ids(cfg)
    total = cfg['N_SAMPLES']
    print(f'\n进度: {len(completed)}/{total} 已完成'
          f'  ({len(completed) * 100 // total}%)')
    if failed:
        print(f'其中 {len(failed)} 个失败')
    print(f'剩余: {total - len(completed)}')


def main():
    parser = argparse.ArgumentParser(description='手性蜂窝数据集生成管理器')
    parser.add_argument('--samples', type=int, default=None,
                        help=f'样本数 (默认 {CONFIG["N_SAMPLES"]})')
    parser.add_argument('--workers', type=int, default=None,
                        help=f'并行进程数 (默认 {CONFIG["MAX_WORKERS"]})')
    parser.add_argument('--memory', type=int, default=None,
                        help=f'Abaqus 内存百分比 (默认 {CONFIG["MEMORY_PCT"]})')
    parser.add_argument('--resume', action='store_true',
                        help='仅恢复中断任务，不重新生成参数')
    parser.add_argument('--retry-failed', action='store_true',
                        help='重试之前失败的样本')
    parser.add_argument('--summary-only', action='store_true',
                        help='仅汇总已有结果，不运行仿真')
    parser.add_argument('--status', action='store_true',
                        help='仅查看进度，不运行仿真')
    parser.add_argument('--fresh', action='store_true',
                        help='重新采样：清除所有已有参数和结果，从头生成')
    parser.add_argument('--server', action='store_true',
                        help='使用服务器预设 (128核/1TB/RAM盘)')
    parser.add_argument('--cpu', type=int, default=None,
                        help=f'每个 Abaqus 作业使用的 CPU 数 (默认 {CONFIG["NUM_CPUS"]})')
    parser.add_argument('--scratch', type=str, default=None,
                        help='Abaqus 暂存目录 (如 R:/abaqus_scratch)')
    args = parser.parse_args()

    # 合并配置
    cfg = dict(CONFIG)
    if args.server:
        for k, v in SERVER_PRESET.items():
            cfg[k] = v
    if args.samples:
        cfg['N_SAMPLES'] = args.samples
    if args.workers:
        cfg['MAX_WORKERS'] = args.workers
    if args.memory:
        cfg['MEMORY_PCT'] = args.memory
    if args.cpu:
        cfg['NUM_CPUS'] = args.cpu
    if args.scratch:
        cfg['SCRATCH_DIR'] = args.scratch

    os.makedirs(cfg['WORK_DIR'], exist_ok=True)

    # ---- 快速命令 ----
    if args.status:
        print_status(cfg)
        return

    if args.summary_only:
        build_summary(cfg)
        return

    # ---- 参数生成 ----
    if args.fresh:
        import shutil
        # 清除旧参数和结果
        for p in [cfg['PARAM_FILE'], cfg['NPZ_FILE'], cfg['SUMMARY_FILE']]:
            fpath = os.path.join(cfg['WORK_DIR'], p)
            if os.path.exists(fpath):
                os.remove(fpath)
        results_dir = os.path.join(cfg['WORK_DIR'], cfg['RESULTS_DIR'])
        if os.path.isdir(results_dir):
            shutil.rmtree(results_dir)
        print('已清除所有历史数据，重新采样')
        generate_parameters(cfg)
    elif args.resume:
        if not os.path.exists(os.path.join(cfg['WORK_DIR'], cfg['PARAM_FILE'])):
            print('[错误] 参数文件不存在，无法恢复。请先不带 --resume 运行一次。')
            sys.exit(1)
        print('恢复模式: 使用已有参数文件')
    else:
        generate_parameters(cfg)

    # ---- 确定待处理样本 ----
    completed = get_completed_ids(cfg)
    pending = [i for i in range(cfg['N_SAMPLES']) if i not in completed]

    if args.retry_failed:
        failed = get_failed_ids(cfg)
        for sid in failed:
            if sid not in completed:
                pending.append(sid)
                remove_failed_marker(cfg, sid)
        pending = sorted(set(pending))

    if not pending:
        print('所有样本已完成！')
        build_summary(cfg)
        return

    print(f'\n开始处理: {len(pending)} 个样本'
          f'  (并行 {cfg["MAX_WORKERS"]} 进程, '
          f'{cfg["NUM_CPUS"]} 核/进程, '
          f'内存 {cfg["MEMORY_PCT"]}%/进程)')
    if cfg['SCRATCH_DIR']:
        print(f'  暂存目录: {cfg["SCRATCH_DIR"]}')
    print_status(cfg)
    print()

    # ---- 并行调度 ----
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=cfg['MAX_WORKERS']) as executor:
        future_map = {executor.submit(run_worker, cfg, sid): sid for sid in pending}

        for i, future in enumerate(as_completed(future_map), 1):
            sid = future_map[future]
            try:
                success = future.result()
            except Exception as e:
                success = False
                print(f'  [{sid}] 异常: {e}')

            # 实时进度
            now_done = len(get_completed_ids(cfg))
            elapsed = time.time() - start_time
            rate = now_done / elapsed if elapsed > 0 else 0
            remaining = cfg['N_SAMPLES'] - now_done
            eta = remaining / rate if rate > 0 else 0

            status_char = '+' if success else '-'
            print(f'[{i}/{len(pending)}] 样本 {sid} {status_char}  '
                  f'({now_done}/{cfg["N_SAMPLES"]} 已完成, '
                  f'ETA {eta / 60:.1f} min)')

    # ---- 汇总 ----
    elapsed = time.time() - start_time
    print(f'\n本轮处理完成，耗时 {elapsed / 60:.1f} 分钟')
    build_summary(cfg)


if __name__ == '__main__':
    main()

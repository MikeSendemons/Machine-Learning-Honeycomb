#!/usr/bin/env python3
"""反向设计主模块：CNN 代理 + NSGA-II 三目标优化。

给定目标力学性能 (E*, ν*, U*) + 容差 ε，在胞元参数场空间用 NSGA-II 搜索 Pareto
前沿，再以容差盒 + 加权折中（ASF/TOPSIS）选解，导出可直接回代 Abaqus 的参数。

代理是唯一的 FEA 替身：进化阶段只前向传播，不调用 Abaqus。

用法见 `python src/inverse_design.py -h` 或文档 §3.5。
"""

import argparse
import json
import os

import numpy as np

from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize

from constants import (GRID, N_CELLS, TARGET_KEYS, TT_SET, TT_THR, RR_LO, RR_HI)
from surrogate import Surrogate


# ============================================================
# 决策变量布局 ↔ 98 维参数场
# ============================================================
def _ring_group_map(grid=GRID):
    """同心环分组：按到中心的 Chebyshev 距离分环（7×7 → 4 环）。"""
    c = (grid - 1) / 2.0
    gm = np.zeros(grid * grid, dtype=int)
    for i in range(grid):
        for j in range(grid):
            gm[i * grid + j] = int(max(abs(i - c), abs(j - c)))
    return gm


def make_layout(mode, grid=GRID, group_map=None):
    """返回决策变量布局: dict(n_var, xl, xu, n_tt, expand)。

    expand: (M, n_var) 决策向量 → (M, 98) 物理参数场 [tt(49) | rr(49)]。
    tt 决策分量始终排在前 n_tt 列（供 Repair 定位）。
    """
    nc = grid * grid
    if mode == 'full':                              # 每胞元独立 (tt_i, rr_i)
        n_tt = nc
        xl = np.concatenate([np.full(nc, TT_SET[0]), np.full(nc, RR_LO)])
        xu = np.concatenate([np.full(nc, TT_SET[1]), np.full(nc, RR_HI)])

        def expand(x):
            return np.asarray(x, np.float64)

    elif mode == 'uniform':                         # 全场同一 (tt, rr)
        n_tt = 1
        xl = np.array([TT_SET[0], RR_LO])
        xu = np.array([TT_SET[1], RR_HI])

        def expand(x):
            x = np.atleast_2d(x)
            tt = np.repeat(x[:, :1], nc, axis=1)
            rr = np.repeat(x[:, 1:2], nc, axis=1)
            return np.concatenate([tt, rr], axis=1)

    elif mode == 'grouped':                         # 按 K 个区域分组，组内同参
        gm = _ring_group_map(grid) if group_map is None else np.asarray(group_map, int)
        K = int(gm.max()) + 1
        n_tt = K
        xl = np.concatenate([np.full(K, TT_SET[0]), np.full(K, RR_LO)])
        xu = np.concatenate([np.full(K, TT_SET[1]), np.full(K, RR_HI)])

        def expand(x):
            x = np.atleast_2d(x)
            tt = x[:, :K][:, gm]                     # (M,K) → 广播到 (M,nc)
            rr = x[:, K:2 * K][:, gm]
            return np.concatenate([tt, rr], axis=1)

    else:
        raise ValueError(f'未知 mode: {mode}')

    return dict(n_var=len(xl), xl=xl, xu=xu, n_tt=n_tt, expand=expand)


# ============================================================
# 壁厚吸附 Repair：把松弛的连续 tt 吸附回 {0.4, 1.2}
# ============================================================
class ThicknessRepair(Repair):
    def __init__(self, n_tt):
        super().__init__()
        self.n_tt = n_tt

    def _do(self, problem, X, **kwargs):
        X = X.copy()
        tt = X[:, :self.n_tt]
        X[:, :self.n_tt] = np.where(tt < TT_THR, TT_SET[0], TT_SET[1])
        return X


# ============================================================
# 三目标问题
# ============================================================
class ChiralInverseProblem(Problem):
    def __init__(self, surrogate, target, layout, objective_spec=None):
        self.sm = surrogate
        self.target = np.asarray(target, float)
        self.expand = layout['expand']
        self.spec = objective_spec or ['match', 'match', 'match']
        super().__init__(n_var=layout['n_var'], n_obj=3, n_ieq_constr=0,
                         xl=layout['xl'], xu=layout['xu'])

    @staticmethod
    def _obj(p, t, kind):
        if kind == 'match':
            return np.abs(p - t) / max(abs(t), 1e-12)   # 相对偏差
        if kind == 'min':
            return p                                     # 直接最小化
        if kind == 'max':
            return -p                                    # 最大化 → 取负
        raise ValueError(kind)

    def _evaluate(self, X, out, *args, **kwargs):
        params = self.expand(X)                          # (M,98) 物理
        pred = self.sm.predict(params)                   # (M,3): E, ν, U
        f = np.empty_like(pred)
        for j in range(3):
            f[:, j] = self._obj(pred[:, j], self.target[j], self.spec[j])
        out['F'] = f


# ============================================================
# 选解：容差盒 + 加权折中（ASF / 归一化加权和兜底）
# ============================================================
def _select_compromise(cand_F, weights):
    w = np.asarray(weights, float)
    w = w / w.sum()
    lo, hi = cand_F.min(0), cand_F.max(0)
    rng = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    Fn = (cand_F - lo) / rng                             # 各目标归一化到 [0,1]
    try:
        from pymoo.decomposition.asf import ASF
        return int(ASF().do(Fn, 1.0 / np.clip(w, 1e-9, None)).argmin())
    except Exception:
        return int((Fn * w).sum(1).argmin())


def _warn_if_target_outside(target, env, target_keys):
    msgs = []
    for j, k in enumerate(target_keys):
        lo, hi = env[j]
        if not (lo <= target[j] <= hi):
            msgs.append(f'  {k}: 目标 {target[j]:.4g} 不在可达域 [{lo:.4g}, {hi:.4g}]')
    if msgs:
        print('WARN: 部分目标超出代理可达域（match 目标可能无法满足容差）:')
        print('\n'.join(msgs))
    return not msgs


# ============================================================
# 导出
# ============================================================
def _export(out_dir, res, sm, layout, target, tol, sel_params, sel_pred,
            feasible, mode, spec, weights, env):
    os.makedirs(out_dir, exist_ok=True)
    tk = sm.target_keys

    X = np.atleast_2d(res.X)
    F = np.atleast_2d(res.F)
    params_all = layout['expand'](X)                     # (P,98)
    pred_all = sm.predict(params_all)                    # (P,3)
    in_tol = np.all(F <= np.asarray(tol), axis=1)

    # ---- pareto.csv ----
    nc = N_CELLS
    header = (['idx'] + [f'tt{i}' for i in range(nc)] + [f'rr{i}' for i in range(nc)]
              + [f'pred_{k}' for k in tk] + [f'f_{k}' for k in tk]
              + ['in_tol'])
    rows = np.concatenate([
        np.arange(len(F)).reshape(-1, 1),
        params_all, pred_all, F, in_tol.reshape(-1, 1).astype(int),
    ], axis=1)
    np.savetxt(os.path.join(out_dir, 'pareto.csv'), rows,
               delimiter=',', header=','.join(header), comments='', fmt='%.6g')

    # ---- selected_params.npy（物理单位，可直接喂 FEM）----
    np.save(os.path.join(out_dir, 'selected_params.npy'),
            np.asarray(sel_params, np.float64))

    # ---- selected_report.json ----
    sel_f = {k: float(abs(sel_pred[j] - target[j]) / max(abs(target[j]), 1e-12))
             for j, k in enumerate(tk)}
    report = {
        'mode': mode,
        'objective_spec': list(spec),
        'target': {k: float(target[j]) for j, k in enumerate(tk)},
        'tolerance': {k: float(tol[j]) for j, k in enumerate(tk)},
        'weights': list(map(float, weights)),
        'selected_prediction': {k: float(sel_pred[j]) for j, k in enumerate(tk)},
        'selected_rel_dev': sel_f,
        'within_tolerance_box': bool(feasible),
        'n_pareto': int(len(F)),
        'n_in_tol': int(in_tol.sum()),
        'reachable_envelope': {k: [float(env[j, 0]), float(env[j, 1])]
                               for j, k in enumerate(tk)},
        'surrogate_mode': sm.mode,
    }
    with open(os.path.join(out_dir, 'selected_report.json'), 'w', encoding='utf-8') as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    # ---- pareto.png：ν–E 与 ν–U 投影 + 容差盒 + 选中解 ----
    try:
        _plot_pareto(out_dir, pred_all, sel_pred, target, tol, tk)
    except Exception as e:
        print(f'WARN: 绘图失败（不影响结果）: {e}')

    print(f'\n产物已写入 {out_dir}/  (pareto.csv, selected_params.npy, '
          f'selected_report.json, pareto.png)')


def _plot_pareto(out_dir, pred_all, sel_pred, target, tol, tk):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    E, nu, U = pred_all[:, 0], pred_all[:, 1], pred_all[:, 2]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    def box(ax, cx, tx, cy, ty):
        x0, x1 = cx - tx * abs(cx), cx + tx * abs(cx)
        y0, y1 = cy - ty * abs(cy), cy + ty * abs(cy)
        ax.add_patch(Rectangle((min(x0, x1), min(y0, y1)),
                               abs(x1 - x0), abs(y1 - y0),
                               fill=False, ec='green', lw=1.8, ls='--',
                               label='容差盒 / tol box'))

    # ν–E
    axes[0].scatter(nu, E, s=10, alpha=0.4, c='steelblue', label='Pareto')
    box(axes[0], target[1], tol[1], target[0], tol[0])
    axes[0].scatter([sel_pred[1]], [sel_pred[0]], s=90, c='red', marker='*',
                    zorder=5, label='selected')
    axes[0].scatter([target[1]], [target[0]], s=70, c='black', marker='+',
                    zorder=5, label='target')
    axes[0].set_xlabel(f'{tk[1]} (ν)'); axes[0].set_ylabel(f'{tk[0]} (E)')
    axes[0].set_title('ν – E'); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    # ν–U
    axes[1].scatter(nu, U, s=10, alpha=0.4, c='darkorange', label='Pareto')
    box(axes[1], target[1], tol[1], target[2], tol[2])
    axes[1].scatter([sel_pred[1]], [sel_pred[2]], s=90, c='red', marker='*',
                    zorder=5, label='selected')
    axes[1].scatter([target[1]], [target[2]], s=70, c='black', marker='+',
                    zorder=5, label='target')
    axes[1].set_xlabel(f'{tk[1]} (ν)'); axes[1].set_ylabel(f'{tk[2]} (U)')
    axes[1].set_title('ν – U'); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'pareto.png'), dpi=150)
    plt.close(fig)


# ============================================================
# 主流程
# ============================================================
def run_inverse_design(target, tol, model=None, mode='full', pop=120, gen=300,
                       seed=1, weights=(1 / 3, 1 / 3, 1 / 3),
                       objectives=('match', 'match', 'match'),
                       out_dir='designs', verbose=True, group_map=None):
    sm = Surrogate(models=model)
    target = np.asarray(target, float)
    tol = np.asarray(tol, float)

    # 可行性预检
    env = sm.reachable_envelope()
    _warn_if_target_outside(target, env, sm.target_keys)

    layout = make_layout(mode, grid=sm.grid, group_map=group_map)
    problem = ChiralInverseProblem(sm, target, layout, objective_spec=list(objectives))
    algorithm = NSGA2(
        pop_size=pop, sampling=LHS(),
        crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20),
        repair=ThicknessRepair(layout['n_tt']),
        eliminate_duplicates=True,
    )
    res = minimize(problem, algorithm, ('n_gen', gen), seed=seed, verbose=verbose)

    # 容差盒筛选
    F = np.atleast_2d(res.F)
    X = np.atleast_2d(res.X)
    mask = np.all(F <= tol, axis=1)
    feasible = bool(mask.any())
    cand_F, cand_X = (F[mask], X[mask]) if feasible else (F, X)

    if not feasible:
        print('\n容差盒为空：目标组合超出当前结构 + 代理可达域。')
        print('  可达域 envelope:')
        for j, k in enumerate(sm.target_keys):
            print(f'    {k}: [{env[j,0]:.4g}, {env[j,1]:.4g}]  目标={target[j]:.4g}')
        print('  建议：放宽 --tol、调整目标，或扩样本域重训代理。从全前沿取最接近解作为参考。')

    best = _select_compromise(cand_F, weights)
    sel_params = layout['expand'](np.atleast_2d(cand_X[best]))[0]   # (98,) 物理
    sel_pred = sm.predict(sel_params)[0]

    print('\n选中设计 / selected:')
    for j, k in enumerate(sm.target_keys):
        rel = abs(sel_pred[j] - target[j]) / max(abs(target[j]), 1e-12)
        print(f'  {k:14s} pred={sel_pred[j]:.4e}  target={target[j]:.4e}  '
              f'rel_dev={rel:.3%}  {"OK" if rel <= tol[j] else "超容差"}')

    _export(out_dir, res, sm, layout, target, tol, sel_params, sel_pred,
            feasible, mode, list(objectives), weights, env)
    return sel_params, sel_pred, feasible


# ============================================================
# CLI
# ============================================================
def main():
    p = argparse.ArgumentParser(
        description='手性蜂窝反向设计：CNN 代理 + NSGA-II 三目标优化',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', default=None,
                   help='代理 checkpoint。缺省=用三个专属网络 '
                        '(cnn_E_eff/poisson/strain_energy.pt)；传单文件=MIMO checkpoint')
    p.add_argument('--target-E', type=float, required=True, help='目标等效模量 (GPa)')
    p.add_argument('--target-nu', type=float, required=True, help='目标泊松比 (无量纲)')
    p.add_argument('--target-U', type=float, required=True, help='目标应变能 (J)')
    p.add_argument('--tol', type=float, nargs=3, default=[0.05, 0.05, 0.05],
                   help='各目标相对容差 ε (E ν U)')
    p.add_argument('--mode', default='full', choices=['full', 'grouped', 'uniform'],
                   help='决策变量参数化')
    p.add_argument('--pop', type=int, default=120, help='种群规模')
    p.add_argument('--gen', type=int, default=300, help='进化代数')
    p.add_argument('--seed', type=int, default=1, help='随机种子')
    p.add_argument('--weights', type=float, nargs=3, default=[1 / 3, 1 / 3, 1 / 3],
                   help='TOPSIS/ASF 权重 (E ν U)，建议 ν 单独给权')
    p.add_argument('--objectives', nargs=3, default=['match', 'match', 'match'],
                   choices=['match', 'min', 'max'],
                   help='每目标类型 (E ν U): match/min/max')
    p.add_argument('--out', default='designs', help='产物目录')
    p.add_argument('--quiet', action='store_true', help='关闭 pymoo 迭代输出')
    args = p.parse_args()

    target = [args.target_E, args.target_nu, args.target_U]  # 顺序 = TARGET_KEYS
    run_inverse_design(
        target=target, tol=args.tol, model=args.model, mode=args.mode,
        pop=args.pop, gen=args.gen, seed=args.seed, weights=args.weights,
        objectives=args.objectives, out_dir=args.out, verbose=not args.quiet)


if __name__ == '__main__':
    main()

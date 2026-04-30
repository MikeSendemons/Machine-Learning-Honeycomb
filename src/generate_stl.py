#!/usr/bin/env python3
"""
手性蜂窝 3D 打印模型生成器 — 输出 STL 文件。

用法:
  python src/generate_stl.py                          # 随机参数
  python src/generate_stl.py --output model.stl        # 指定输出
  python src/generate_stl.py --seed 42                 # 固定种子
  python src/generate_stl.py --wall 1.5                # 统—壁厚 (mm)
"""

import argparse
import math
import os
import sys

import numpy as np

_src = os.path.dirname(os.path.abspath(__file__))
if _src not in sys.path:
    sys.path.insert(0, _src)

from modeling import assemble_cells


def _arc_center(arch):
    """计算圆弧的圆心坐标。"""
    xs, ys = arch['start']
    xe, ye = arch['end']
    tx, ty = arch['tangent']
    A = np.array([[tx, ty], [2 * (xe - xs), 2 * (ye - ys)]])
    b = np.array([xs * tx + ys * ty, xe * xe - xs * xs + ye * ye - ys * ys])
    cx, cy = np.linalg.solve(A, b)
    return float(cx), float(cy)


def _build_line_wall(p1, p2, thickness, height):
    """为一条直线段生成矩形墙体三角网格（12 个三角形）。"""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return np.zeros((0, 3, 3))

    nx, ny = -dy / length, dx / length  # 垂直方向单位向量
    ox, oy = nx * thickness / 2, ny * thickness / 2

    v = np.array([
        [x1 - ox, y1 - oy, 0.0],       # 0
        [x1 + ox, y1 + oy, 0.0],       # 1
        [x2 + ox, y2 + oy, 0.0],       # 2
        [x2 - ox, y2 - oy, 0.0],       # 3
        [x1 - ox, y1 - oy, height],    # 4
        [x1 + ox, y1 + oy, height],    # 5
        [x2 + ox, y2 + oy, height],    # 6
        [x2 - ox, y2 - oy, height],    # 7
    ])

    idx = np.array([
        [0, 3, 2], [0, 2, 1],   # bottom
        [4, 5, 6], [4, 6, 7],   # top
        [1, 2, 6], [1, 6, 5],   # +offset side
        [3, 0, 4], [3, 4, 7],   # -offset side
        [0, 1, 5], [0, 5, 4],   # p1 end
        [3, 7, 6], [3, 6, 2],   # p2 end
    ])
    return v[idx].astype(np.float32)


def _build_arc_wall(arch, thickness, height, n_seg=10):
    """为一条圆弧生成弯曲墙体三角网格。"""
    cx, cy = _arc_center(arch)
    xs, ys = arch['start']
    xe, ye = arch['end']
    tx, ty = arch['tangent']

    # 起止角度
    sa = math.atan2(ys - cy, xs - cx)
    ea = math.atan2(ye - cy, xe - cx)
    # 选择劣弧方向
    if ea <= sa:
        ea += 2 * math.pi
    if ea - sa > math.pi:
        sa, ea = ea, sa
        if ea <= sa:
            ea += 2 * math.pi

    r = math.hypot(xs - cx, ys - cy)

    # 将弧两端延长，使弧墙侧壁与菱形墙重叠（消除交汇处缝隙）
    ext = thickness / 2          # 每端延长量
    d_ang = ext / r              # 延长对应的角度增量
    sa_ext = sa - d_ang
    ea_ext = ea + d_ang

    n_total = n_seg + 2
    angles = np.linspace(sa_ext, ea_ext, n_total + 1)

    triangles = []
    for i in range(n_total):
        a1, a2 = angles[i], angles[i + 1]

        # 内外边上的点
        p_in_1 = (cx + (r - thickness / 2) * math.cos(a1),
                  cy + (r - thickness / 2) * math.sin(a1))
        p_out_1 = (cx + (r + thickness / 2) * math.cos(a1),
                   cy + (r + thickness / 2) * math.sin(a1))
        p_in_2 = (cx + (r - thickness / 2) * math.cos(a2),
                  cy + (r - thickness / 2) * math.sin(a2))
        p_out_2 = (cx + (r + thickness / 2) * math.cos(a2),
                   cy + (r + thickness / 2) * math.sin(a2))

        # 8 个顶点: 底 4 个, 顶 4 个
        v = np.array([
            [p_in_1[0], p_in_1[1], 0.0],
            [p_out_1[0], p_out_1[1], 0.0],
            [p_out_2[0], p_out_2[1], 0.0],
            [p_in_2[0], p_in_2[1], 0.0],
            [p_in_1[0], p_in_1[1], height],
            [p_out_1[0], p_out_1[1], height],
            [p_out_2[0], p_out_2[1], height],
            [p_in_2[0], p_in_2[1], height],
        ])

        idx = np.array([
            [0, 3, 2], [0, 2, 1],   # bottom
            [4, 5, 6], [4, 6, 7],   # top
            [1, 2, 6], [1, 6, 5],   # outer
            [3, 0, 4], [3, 4, 7],   # inner
            [0, 1, 5], [0, 5, 4],   # seg start
            [3, 7, 6], [3, 6, 2],   # seg end
        ])
        triangles.append(v[idx])
    return np.concatenate(triangles, axis=0).astype(np.float32)


def generate_stl(x_number=11, y_number=11, l=10.0, height=20.0,
                 wall_thickness=None, seed=None, output='chiral_honeycomb.stl'):
    """
    生成手性蜂窝 3D 打印模型并保存为 STL。

    参数:
        x_number, y_number: 网格数量
        l: 胞元边长 (mm)
        height: 模型高度 (mm)
        wall_thickness: 统—壁厚，为 None 则每胞元取 tt[ij] (1 或 2 mm)
        seed: 随机种子
        output: 输出 STL 路径
    """
    rng = np.random.RandomState(seed)
    rr = rng.rand(x_number, y_number) + 2.0
    tt = rng.choice([1, 2], size=(x_number, y_number))

    if wall_thickness is not None:
        tt = np.full_like(tt, wall_thickness)

    all_lines, _, all_arches, _, _, _ = assemble_cells(
        x_number, y_number, l, rr, tt, center_offset=True)

    # 收集所有三角形的顶点数组
    all_tris = []

    # 顺序与 assemble_cells 一致: i 外层, j 内层
    # 每个胞元产生 4 条直线和 4 条圆弧
    idx = 0
    for i in range(x_number):
        for j in range(y_number):
            t = tt[i, j]
            # 4 条直线（菱形）
            segs = all_lines[idx * 4:idx * 4 + 4]
            for seg in segs:
                tri = _build_line_wall(seg[0], seg[1], t, height)
                if len(tri) > 0:
                    all_tris.append(tri)
            idx += 1

    # 圆弧: 顺序与直线一致
    idx = 0
    for i in range(x_number):
        for j in range(y_number):
            t = tt[i, j]
            archs = all_arches[idx * 4:idx * 4 + 4]
            for arch in archs:
                tri = _build_arc_wall(arch, t, height)
                all_tris.append(tri)
            idx += 1

    if not all_tris:
        print('未生成任何三角形。')
        return

    vertices = np.concatenate(all_tris, axis=0)

    # 写入 STL
    from stl import mesh
    stl_mesh = mesh.Mesh(np.zeros(len(vertices), dtype=mesh.Mesh.dtype))
    for i, tri in enumerate(vertices):
        stl_mesh.vectors[i] = tri

    # 确保目录存在
    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    stl_mesh.save(output)

    # 统计
    bbox_min = vertices.reshape(-1, 3).min(axis=0)
    bbox_max = vertices.reshape(-1, 3).max(axis=0)
    print(f'STL 已保存: {output}')
    print(f'  网格: {x_number}x{y_number}, 胞元边长 l={l}mm')
    print(f'  壁厚: {"统一 " + str(wall_thickness) + "mm" if wall_thickness else "1~2mm"}')
    print(f'  尺寸: {bbox_max[0]-bbox_min[0]:.0f} x {bbox_max[1]-bbox_min[1]:.0f} x {height:.0f} mm')
    print(f'  三角形数: {len(vertices)}')
    print(f'  体积估算: ~{len(all_tris) * t * height * l * 2:.0f} mm3')


def main():
    parser = argparse.ArgumentParser(description='手性蜂窝 3D 打印模型生成器')
    parser.add_argument('--output', default='chiral_honeycomb.stl')
    parser.add_argument('--x-number', type=int, default=11)
    parser.add_argument('--y-number', type=int, default=11)
    parser.add_argument('--cell-size', type=float, default=10,
                        help='胞元边长 l (mm)')
    parser.add_argument('--height', type=float, default=20,
                        help='模型高度 (mm)')
    parser.add_argument('--wall', type=float, default=None,
                        help='统—壁厚 (mm)，不指定则每胞元随机 1 或 2')
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    generate_stl(
        x_number=args.x_number,
        y_number=args.y_number,
        l=args.cell_size,
        height=args.height,
        wall_thickness=args.wall,
        seed=args.seed,
        output=args.output,
    )


if __name__ == '__main__':
    main()

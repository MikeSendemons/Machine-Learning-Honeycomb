#!/usr/bin/env python3
"""
手性蜂窝结构 DXF 生成器 — 随机生成一个算例并输出 DXF 文件。

用法:
  python generate_dxf.py                    # 使用随机参数
  python generate_dxf.py --output sample.dxf  # 指定输出文件名
  python generate_dxf --seed 42             # 固定随机种子
"""
import argparse
import math
import sys
import os
import numpy as np

_src = os.path.dirname(os.path.abspath(__file__))
if _src not in sys.path:
    sys.path.insert(0, _src)

from modeling import assemble_cells
import ezdxf


def compute_arc_center(start, end, tangent):
    """
    由圆弧的起点、终点和起点切线向量计算圆心坐标。

    原理:
      圆心在过起点且与切线垂直的直线上，且到起点和终点距离相等。
    """
    xs, ys = start
    xe, ye = end
    tx, ty = tangent

    # 法向量与切线垂直: (cx-xs, cy-ys) · (tx, ty) = 0
    # 即: tx*cx + ty*cy = xs*tx + ys*ty
    # 等距条件: (cx-xs)² + (cy-ys)² = (cx-xe)² + (cy-ye)²
    # 即: 2*(xe-xs)*cx + 2*(ye-ys)*cy = xe² - xs² + ye² - ys²

    A = np.array([[tx, ty],
                  [2*(xe - xs), 2*(ye - ys)]])
    b = np.array([xs*tx + ys*ty,
                  xe*xe - xs*xs + ye*ye - ys*ys])

    cx, cy = np.linalg.solve(A, b)
    return float(cx), float(cy)


def arc_to_dxf_params(start, end, tangent):
    """将 start/end/tangent 弧定义转为 DXF ARC 参数 (cx, cy, r, start_deg, end_deg)。"""
    cx, cy = compute_arc_center(start, end, tangent)
    r = math.hypot(cx - start[0], cy - start[1])

    sa = math.degrees(math.atan2(start[1] - cy, start[0] - cx)) % 360
    ea = math.degrees(math.atan2(end[1] - cy, end[0] - cx)) % 360

    # 始终画劣弧（<= 180° 扫掠角）
    ccw_ea = ea if ea > sa else ea + 360
    if ccw_ea - sa > 180:
        # CCW 从起点到终点扫过 >180°，交换起止角以画劣弧
        sa, ea = ea, sa

    # DXF ARC 总是逆时针，确保 end_angle > start_angle
    if ea <= sa:
        ea += 360

    return cx, cy, r, sa, ea


def sample_arc_points(start, end, tangent, n=30):
    """将弧采样为多段线点集，用于 SVG/预览。"""
    cx, cy, r, sa, ea = arc_to_dxf_params(start, end, tangent)
    angles = np.linspace(math.radians(sa), math.radians(ea), n)
    pts = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]
    return pts


def generate_dxf(x_number=11, y_number=11, l=10, seed=None, output='chiral_structure.dxf'):
    """生成随机手性蜂窝结构的 DXF 文件。"""
    rng = np.random.RandomState(seed)
    rr = rng.rand(x_number, y_number) + 2.0   # [2, 3)
    tt = rng.choice([1, 2], size=(x_number, y_number))

    all_lines, _, all_arches, _, _, _ = assemble_cells(
        x_number, y_number, l, rr, tt, center_offset=True)

    doc = ezdxf.new('R2010')
    msp = doc.modelspace()

    # 绘制直线
    for seg in all_lines:
        if len(seg) >= 2:
            msp.add_line(seg[0], seg[1])

    # 绘制圆弧
    for arch in all_arches:
        cx, cy, r, sa, ea = arc_to_dxf_params(
            arch['start'], arch['end'], arch['tangent'])
        msp.add_arc((cx, cy), r, sa, ea)

    doc.saveas(output)
    return output, rr, tt


def main():
    parser = argparse.ArgumentParser(description='手性蜂窝结构 DXF 生成器')
    parser.add_argument('--output', default='chiral_structure.dxf',
                        help='输出 DXF 文件路径')
    parser.add_argument('--x-number', type=int, default=11,
                        help='X 方向胞元数')
    parser.add_argument('--y-number', type=int, default=11,
                        help='Y 方向胞元数')
    parser.add_argument('--cell-size', type=float, default=10,
                        help='胞元边长 l')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子（固定后可复现）')
    args = parser.parse_args()

    output, rr, tt = generate_dxf(
        x_number=args.x_number,
        y_number=args.y_number,
        l=args.cell_size,
        seed=args.seed,
        output=args.output,
    )

    print(f'DXF 已生成: {output}')
    print(f'  网格: {args.x_number}×{args.y_number}')
    print(f'  胞元边长 l = {args.cell_size}')
    print(f'  rr 范围: [{rr.min():.3f}, {rr.max():.3f}]')
    print(f'  tt 取值: 1×{np.sum(tt==1)}, 2×{np.sum(tt==2)}')


if __name__ == '__main__':
    main()

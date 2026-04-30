# -*- coding: utf-8 -*-
# 该模块作用为生成胞元模型
import numpy as np

def translate_point(point, dx, dy):
    """平移一个点，并确保返回普通浮点数"""
    x = float(point[0]) + float(dx)
    y = float(point[1]) + float(dy)
    return (x, y)

def translate_line(line_segment, dx, dy):
    """平移一条直线段（点列表）"""
    return [translate_point(p, dx, dy) for p in line_segment]

def translate_arch(arch_dict, dx, dy):
    """平移一个圆弧字典"""
    return {
        'start': translate_point(arch_dict['start'], dx, dy),
        'end': translate_point(arch_dict['end'], dx, dy),
        'tangent': arch_dict['tangent']  # 切线向量不变
    }

def translate_circle(circle_data, dx, dy):
    """平移一个圆（圆心和圆周点）"""
    if len(circle_data) == 2:
        return [translate_point(circle_data[0], dx, dy),
                translate_point(circle_data[1], dx, dy)]
    return circle_data

def translate_ellips(ellips_data, dx, dy):
    """平移一个椭圆（三个点）"""
    if len(ellips_data) == 3:
        return [translate_point(ellips_data[0], dx, dy),
                translate_point(ellips_data[1], dx, dy),
                translate_point(ellips_data[2], dx, dy)]
    return ellips_data

def single_cell_generation(r, l):
    """
    生成单个胞元的几何数据
    
    参数:
    r: 胞元半径
    t: 胞元厚度
    l: 胞元边长
    
    返回:
    line: 直线列表，每个元素为一条直线的点坐标列表[(x1,y1), (x2,y2), ...]
    sp_line: 样条曲线列表，每个元素为控制点列表
    arch: 圆弧列表，每个元素为圆弧的几何参数
    circle: 圆列表，每个元素为[(圆心x,圆心y), (圆周点x,圆周点y)]
    ellips: 椭圆列表，每个元素为三个点[(中心x,中心y), (长轴点x,长轴点y), (短轴点x,短轴点y)]
    """
    line = []
    sp_line = []
    arch = []
    circle = []
    ellips = []
    
    # 1. 存储直线
    # 四条直线构成一个菱形
    line1 = [(0.0, r), (-r, 0.0)]  # 从(0,r)到(-r,0)
    line2 = [(-r, 0.0), (0.0, -r)]  # 从(-r,0)到(0,-r)
    line3 = [(0.0, -r), (r, 0.0)]  # 从(0,-r)到(r,0)
    line4 = [(r, 0.0), (0.0, r)]  # 从(r,0)到(0,r)
    
    line.append(line1)
    line.append(line2)
    line.append(line3)
    line.append(line4)
    
    # 2. 存储圆弧
    # 四条圆弧连接直线端点与外框
    # 每条圆弧由起点、终点和切线向量定义
    arch1 = {
        'start': (0.0, 0.5*l),
        'end': (r, 0.0),
        'tangent': (1.0, 0.0)
    }
    arch2 = {
        'start': (-0.5*l, 0.0),
        'end': (0.0, r),
        'tangent': (0.0, 1.0)
    }
    arch3 = {
        'start': (0.0, -0.5*l),
        'end': (-r, 0.0),
        'tangent': (-1.0, 0.0)
    }
    arch4 = {
        'start': (0.5*l, 0.0),
        'end': (0.0, -r),
        'tangent': (0.0, -1.0)
    }
    
    arch.append(arch1)
    arch.append(arch2)
    arch.append(arch3)
    arch.append(arch4)
    
    # 3. sp_line, circle, ellips 暂时为空，预留扩展
    
    return line, sp_line, arch, circle, ellips

def assemble_cells(x_number, y_number, l, rr=None, tt=None, center_offset=True):
    """
    组装多个胞元，生成全局坐标下的几何数据
    
    参数:
    x_number: x方向胞元个数
    y_number: y方向胞元个数
    l: 胞元边长
    rr: 半径矩阵，形状为(x_number, y_number)，如果为None则生成随机矩阵
    tt: 厚度矩阵，形状为(x_number, y_number)，如果为None则生成随机矩阵
    center_offset: 是否添加0.5偏移（True: 胞元中心在(i+0.5, j+0.5)*l, False: 胞元中心在(i, j)*l）
    
    返回:
    all_lines: 所有直线的全局坐标列表
    all_sp_lines: 所有样条曲线的全局坐标列表
    all_arches: 所有圆弧的全局坐标列表
    all_circles: 所有圆的全局坐标列表
    all_ellipses: 所有椭圆的全局坐标列表
    cell_boundaries: 每个胞元的边界信息，形状为(x_number, y_number, 4)，每个元素为字典
    """
    import numpy as np
    
    # 生成随机半径和厚度矩阵（如果未提供）
    if rr is None:
        rr = np.random.rand(x_number, y_number) + 2  # 范围2-3
    if tt is None:
        tt = np.random.rand(x_number, y_number) + 1  # 范围1-2
    
    # 初始化全局列表
    all_lines = []
    all_sp_lines = []
    all_arches = []
    all_circles = []
    all_ellipses = []
    
    # 初始化胞元边界信息
    cell_boundaries = np.empty((x_number, y_number, 4), dtype=object)
    
    # 遍历所有胞元
    for i in range(x_number):
        for j in range(y_number):
            r = rr[i, j]
            t = tt[i, j]
            
            # 获取单个胞元的几何数据
            lines, sp_lines, arches, circles, ellipses = single_cell_generation(r, l)
            
            # 计算平移向量（胞元中心点坐标）
            if center_offset:
                dx = (i + 0.5) * l
                dy = (j + 0.5) * l
            else:
                dx = i * l
                dy = j * l
            
            # 平移直线并添加到全局列表
            for line_seg in lines:
                translated_line = translate_line(line_seg, dx, dy)
                all_lines.append(translated_line)
            
            # 平移样条曲线
            for sp_line_seg in sp_lines:
                translated_sp_line = translate_line(sp_line_seg, dx, dy)
                all_sp_lines.append(translated_sp_line)
            
            # 平移圆弧并添加到全局列表
            cell_arches = []
            for arch_idx, arch_dict in enumerate(arches):
                translated_arch = translate_arch(arch_dict, dx, dy)
                all_arches.append(translated_arch)
                cell_arches.append(translated_arch)
                
                # 存储边界信息
                # 边界索引：0-右边界，1-上边界，2-左边界，3-下边界
                cell_boundaries[i, j, arch_idx] = {
                    'arch': translated_arch,
                    'center': (dx, dy),
                    'cell_coords': (i, j),
                    'boundary_idx': arch_idx,
                    'boundary_type': ['right', 'top', 'left', 'bottom'][arch_idx]
                }
           
            # 平移圆
            for circle_data in circles:
                translated_circle = translate_circle(circle_data, dx, dy)
                all_circles.append(translated_circle)
            
            # 平移椭圆
            for ellipse_data in ellipses:
                translated_ellipse = translate_ellips(ellipse_data, dx, dy)
                all_ellipses.append(translated_ellipse)
    
    return all_lines, all_sp_lines, all_arches, all_circles, all_ellipses, cell_boundaries

# -*- coding: utf-8 -*-
# ============================================================
# Abaqus 闭环校核 —— 兼容 Abaqus 2021 / Python 2.7
#
# 把反向设计选出的参数 (designs/selected_params.npy) 回代有限元，
# 复算真实 {E_eff_GPa, poisson, strain_energy}，并与代理预测对比、判定是否落入容差。
#
# 重要：本脚本**自包含**，不 import simulation_core（那是 Abaqus 2024 / Python 3.10
# 写法，含 f-string，在 2.7 下会直接语法错误无法导入）。这里把 run_simulation 的
# FEA 流程以 2.7 语法原样移植，仅依赖 modeling.assemble_cells（2/3 兼容）。
# 后处理读取 ALLIE 作为 strain_energy，与生成数据集时的口径一致。
#
# 两种运行方式：
#   1) 命令行批处理（推荐，后台无界面）:
#        abq2021 cae noGUI=src/verify_design.py -- designs/selected_params.npy
#      （abq2021 = C:\SIMULIA\Commands\abq2021.bat）
#   2) GUI 手动运行: 打开 Abaqus/CAE → File → Run Script... → 选择本文件。
#      GUI 下没有 “-- 参数”，脚本自动使用下面 RUN_CONFIG 里的默认路径。
#      注意：脚本会调用 Mdb() 新建模型，会清空当前 CAE 中未保存的工作。
# ============================================================

from __future__ import print_function

import os
import sys
import json

# ============================================================
# 项目根目录。GUI 的 File>Run Script 下 __file__ 常常未定义，无法自动定位；
# 故给一个绝对路径兜底。若仓库被移动，改这一行即可。
# ============================================================
PROJECT_ROOT = r'E:\python_work\mp'

# ---- 让脚本无论从哪运行都能 import modeling，并定位仓库根 ----
try:
    _THIS = os.path.dirname(os.path.abspath(__file__))      # .../src （命令行/批处理下可用）
except NameError:
    _THIS = os.path.join(PROJECT_ROOT, 'src')               # GUI Run Script 兜底
# 若 __file__ 指向别处但 src 不存在，回退到 PROJECT_ROOT/src
if not os.path.isfile(os.path.join(_THIS, 'modeling.py')):
    _THIS = os.path.join(PROJECT_ROOT, 'src')
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)
_REPO = os.path.dirname(_THIS)                              # 仓库根
if not os.path.isdir(os.path.join(_REPO, 'designs')) and os.path.isdir(
        os.path.join(PROJECT_ROOT, 'designs')):
    _REPO = PROJECT_ROOT

# ============================================================
# 运行配置（GUI 手动运行时，按需修改这里）
# ============================================================
RUN_CONFIG = {
    'params_path': os.path.join(_REPO, 'designs', 'selected_params.npy'),
    'report_path': os.path.join(_REPO, 'designs', 'selected_report.json'),
    'result_path': os.path.join(_REPO, 'designs', 'verify_result.json'),
    'sample_id':   99999,
    'num_cpus':    8,        # 显式动力学域分解核数；本机 12 物理核，8 核约 8x 加速
    'memory_pct':  80,
    'l':           10,
    'h':           20,
    'keep_files':  True,     # True 保留 odb/cae 供 GUI 检视；False 跑完清理
}

import numpy as np

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import *
from modeling import assemble_cells

TARGET_KEYS = ['E_eff', 'poisson', 'strain_energy']
# run_simulation 返回键 -> 目标键
FEM_KEY = {'E_eff': 'E_eff_GPa', 'poisson': 'poisson', 'strain_energy': 'strain_energy'}


# ============================================================
# FEA 流程（simulation_core.run_simulation 的 2.7 移植，逻辑等价）
# ============================================================
def run_simulation(rr, tt, sample_id, x_number, y_number, l=10, h=20,
                   memory_pct=80, num_cpus=1, keep_files=True):
    Mdb()

    # 材料
    mdb.models['Model-1'].Material(name='fw')
    mdb.models['Model-1'].materials['fw'].Elastic(table=((80.0, 0.4),))
    mdb.models['Model-1'].materials['fw'].Density(table=((1.2e-9,),))

    # 草图
    s = mdb.models['Model-1'].ConstrainedSketch(name='__profile__', sheetSize=100.0)
    s.setPrimaryObject(option=STANDALONE)

    all_lines, all_sp_lines, all_arches, all_circles, all_ellipses, cell_boundaries = \
        assemble_cells(x_number, y_number, l, rr, tt, center_offset=True)

    if all_lines:
        for linegroup in all_lines:
            s.Line(point1=linegroup[0], point2=linegroup[1])
    if all_arches:
        for arch in all_arches:
            s.ArcByStartEndTangent(
                point1=arch['start'], point2=arch['end'], vector=arch['tangent'])

    p = mdb.models['Model-1'].Part(name='Part-1', dimensionality=THREE_D,
                                   type=DEFORMABLE_BODY)
    p = mdb.models['Model-1'].parts['Part-1']
    p.BaseShellExtrude(sketch=s, depth=h)
    s.unsetPrimaryObject()
    del mdb.models['Model-1'].sketches['__profile__']

    # 逐胞元赋壳截面
    f = p.faces
    tol = 0.01
    for i in range(x_number):
        for j in range(y_number):
            faces = f.getByBoundingBox(
                l * i - tol, l * j - tol, -1,
                l * (i + 1) + tol, l * (j + 1) + tol, h + 1)
            region = p.Set(faces=faces, name='Set-%d-%d' % (i, j))
            thickness = tt[i, j]
            mdb.models['Model-1'].HomogeneousShellSection(
                name='Section-%d-%d' % (i, j),
                preIntegrate=OFF, material='fw', thicknessType=UNIFORM,
                thickness=thickness, thicknessField='', nodalThicknessField='',
                idealization=NO_IDEALIZATION, poissonDefinition=DEFAULT,
                thicknessModulus=None, temperature=GRADIENT, useDensity=OFF,
                integrationRule=SIMPSON, numIntPts=5)
            p.SectionAssignment(
                region=region, sectionName='Section-%d-%d' % (i, j),
                offset=0.0, offsetType=MIDDLE_SURFACE, offsetField='',
                thicknessAssignment=FROM_SECTION)

    try:
        p.RemoveRedundantEntities(vertexList=p.vertices, edgeList=p.edges)
    except Exception:
        pass

    # 装配
    a = mdb.models['Model-1'].rootAssembly
    a.DatumCsysByDefault(CARTESIAN)
    a.Instance(name='Part-1', part=mdb.models['Model-1'].parts['Part-1'], dependent=ON)

    # 质量
    mp = mdb.models['Model-1'].rootAssembly.getMassProperties(useMesh=True)
    mass = mp['mass']

    # 边界节点集
    v1 = a.instances['Part-1'].vertices
    verts1 = v1.getByBoundingBox(l * x_number, 0, 0, l * x_number + 0.1, l * y_number, h + 1)
    verts2 = v1.getByBoundingBox(0, -0.1, 0, l * x_number, 0.1, h + 1)
    verts3 = v1.getByBoundingBox(0, y_number * l - 0.1, 0, l * x_number, y_number * l + 0.1, h + 1)
    a.Set(vertices=verts1, name='Right_side')
    a.Set(vertices=verts2, name='down_side')
    a.Set(vertices=verts3, name='up_side')

    # 分析步
    mdb.models['Model-1'].ExplicitDynamicsStep(name='Step-1', previous='Initial',
                                               improvedDtMethod=ON)

    # 历史输出
    sets = mdb.models['Model-1'].rootAssembly.sets
    for label, region_name in [('right', 'Right_side'), ('down', 'down_side'),
                               ('up', 'up_side')]:
        mdb.models['Model-1'].HistoryOutputRequest(
            name='H-Output-%s' % label, createStepName='Step-1',
            variables=('U1', 'U2', 'U3', 'UR1', 'UR2', 'UR3',
                       'COOR1', 'COOR2', 'COOR3', 'RF1', 'RF2', 'RF3'),
            region=sets[region_name], sectionPoints=DEFAULT, rebar=EXCLUDE)
    mdb.models['Model-1'].HistoryOutputRequest(
        name='H-Output-energy', createStepName='Step-1',
        variables=('ALLSE',), region=MODEL, sectionPoints=DEFAULT, rebar=EXCLUDE)

    # 接触（无摩擦自接触）
    mdb.models['Model-1'].ContactProperty('IntProp-1')
    mdb.models['Model-1'].interactionProperties['IntProp-1'].TangentialBehavior(
        formulation=FRICTIONLESS)
    mdb.models['Model-1'].interactionProperties['IntProp-1'].NormalBehavior(
        pressureOverclosure=HARD, allowSeparation=ON,
        constraintEnforcementMethod=DEFAULT)
    mdb.models['Model-1'].ContactExp(name='Int-1', createStepName='Initial')
    mdb.models['Model-1'].interactions['Int-1'].includedPairs.setValuesInStep(
        stepName='Initial', useAllstar=ON)
    mdb.models['Model-1'].interactions['Int-1'].contactPropertyAssignments.appendInStep(
        stepName='Initial', assignments=((GLOBAL, SELF, 'IntProp-1'),))

    # 载荷：左边固定，右边 U1=-10（压缩）
    mdb.models['Model-1'].TabularAmplitude(
        name='Amp-1', timeSpan=STEP, smooth=SOLVER_DEFAULT,
        data=((0.0, 0.0), (1.0, 1.0)))
    e1 = a.instances['Part-1'].edges
    edges1 = e1.getByBoundingBox(0, 0, -0.1, 0, y_number * l, h + 0.1)
    edges4 = e1.getByBoundingBox(l * x_number, 0, 0, l * x_number + 0.1, l * y_number, h + 1)

    region = a.Set(edges=edges1, name='Set-3')
    mdb.models['Model-1'].DisplacementBC(
        name='BC-1', createStepName='Step-1',
        region=region, u1=0.0, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0,
        amplitude=UNSET, fixed=OFF, distributionType=UNIFORM, fieldName='', localCsys=None)

    region = a.Set(edges=edges4, name='Set-4')
    mdb.models['Model-1'].DisplacementBC(
        name='BC-2', createStepName='Step-1',
        region=region, u1=-10.0, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0,
        amplitude='Amp-1', fixed=OFF, distributionType=UNIFORM, fieldName='', localCsys=None)

    # 网格
    p = mdb.models['Model-1'].parts['Part-1']
    pickedRegions = p.faces[0:]
    p.seedPart(size=1, deviationFactor=0.1, minSizeFactor=0.1)
    elemType1 = mesh.ElemType(elemCode=S4R, elemLibrary=EXPLICIT,
                              secondOrderAccuracy=OFF, hourglassControl=DEFAULT)
    elemType2 = mesh.ElemType(elemCode=S3R, elemLibrary=EXPLICIT)
    all_faces_set = p.Set(name='AllFaces', faces=pickedRegions)
    p.setElementType(regions=all_faces_set, elemTypes=(elemType1, elemType2))
    p.generateMesh()
    a.regenerate()

    # 作业
    job_name = 'Job-Tr-chiral-%d' % sample_id
    mdb.Job(name=job_name, model='Model-1', description='', type=ANALYSIS,
            explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE,
            echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF,
            userSubroutine='', scratch='', resultsFormat=ODB,
            multiprocessingMode=THREADS, numCpus=num_cpus, numDomains=num_cpus,
            numGPUs=0, memory=memory_pct, memoryUnits=PERCENTAGE,
            getMemoryFromAnalysis=True)

    job = mdb.jobs[job_name]
    job.submit(consistencyChecking=OFF)
    job.waitForCompletion()

    # ---- 后处理 ----
    o2 = session.openOdb(name='%s.odb' % job_name)
    s1 = o2.steps['Step-1']

    tol_pos = 0.1
    x_max = x_number * l
    y_max = y_number * l
    rightside, downside, upside = [], [], []

    assembly_region = s1.historyRegions['Assembly ASSEMBLY']
    energy = assembly_region.historyOutputs['ALLIE'].data[-1][1]   # 与数据集口径一致

    for name in s1.historyRegions.keys():
        if 'Node PART-1.' in name:
            region = s1.historyRegions[name]
            coor1_0 = region.historyOutputs['COOR1'].data[0][1]
            coor2_0 = region.historyOutputs['COOR2'].data[0][1]
            if abs(coor1_0 - x_max) < tol_pos:
                rightside.append(region)
            elif abs(coor2_0) < tol_pos:
                downside.append(region)
            elif abs(coor2_0 - y_max) < tol_pos:
                upside.append(region)

    if not rightside:
        o2.close()
        return {'mass': mass, 'error': 'no right-boundary nodes'}

    U1_all = np.array([r.historyOutputs['U1'].data[-1][1] for r in rightside])
    RF1_all = np.array([r.historyOutputs['RF1'].data[-1][1] for r in rightside])
    U2_down = np.array([r.historyOutputs['U2'].data[-1][1] for r in downside]) if downside else np.array([0.0])
    U2_up = np.array([r.historyOutputs['U2'].data[-1][1] for r in upside]) if upside else np.array([0.0])

    epsilon_x = np.mean(U1_all) / (x_number * l)
    epsilon_y = (np.mean(U2_up) - np.mean(U2_down)) / (y_number * l)
    poisson = -epsilon_y / epsilon_x if abs(epsilon_x) > 1e-12 else 0.0

    F_total = np.sum(RF1_all)
    cross_section_area = y_number * l * h
    E_eff = (F_total / cross_section_area) / epsilon_x
    E_eff_GPa = E_eff / 1000.0

    o2.close()

    if keep_files:
        try:
            mdb.saveAs(os.path.join(os.getcwd(), 'chiral-Tr-%d' % sample_id))
        except Exception:
            pass

    return {'E_eff_GPa': E_eff_GPa, 'poisson': poisson, 'mass': mass,
            'strain_energy': energy}


# ============================================================
# 入口
# ============================================================
def _params_path_from_args():
    """命令行 '-- <path>' 优先；否则用 RUN_CONFIG 默认（GUI 模式）。"""
    if '--' in sys.argv:
        rest = sys.argv[sys.argv.index('--') + 1:]
        if rest:
            return rest[0], (rest[1] if len(rest) > 1 else None)
    return RUN_CONFIG['params_path'], None


def main():
    params_path, report_override = _params_path_from_args()
    report_path = report_override or RUN_CONFIG['report_path']

    if not os.path.exists(params_path):
        print('ERROR: params file not found: %s' % params_path)
        print('  （GUI 运行请确认 RUN_CONFIG["params_path"]，或先跑 inverse_design.py 生成）')
        return

    p = np.load(params_path)                       # (98,) 物理: [tt(49) | rr(49)]
    p = np.asarray(p).ravel()
    nc = p.size // 2
    g = int(round(nc ** 0.5))
    tt = p[:nc].reshape(g, g)
    rr = p[nc:].reshape(g, g)

    print('=' * 60)
    print('Inverse-design FEM verification (Abaqus 2021 / py2.7)')
    print('  params : %s' % params_path)
    print('  grid   : %dx%d   tt in {%.3g..%.3g}   rr in [%.3g, %.3g]'
          % (g, g, tt.min(), tt.max(), rr.min(), rr.max()))
    print('=' * 60)

    res = run_simulation(
        rr=rr, tt=tt, sample_id=RUN_CONFIG['sample_id'],
        x_number=g, y_number=g, l=RUN_CONFIG['l'], h=RUN_CONFIG['h'],
        memory_pct=RUN_CONFIG['memory_pct'], num_cpus=RUN_CONFIG['num_cpus'],
        keep_files=RUN_CONFIG['keep_files'])
    print('\nFEM result:', res)

    out = {'params_path': params_path, 'fem': {}, 'surrogate': {},
           'rel_dev': {}, 'tolerance': {}, 'pass': {}}
    for k in TARGET_KEYS:
        if FEM_KEY[k] in res:
            out['fem'][k] = float(res[FEM_KEY[k]])
    if 'mass' in res:
        out['fem']['mass'] = float(res['mass'])
    if 'error' in res:
        out['error'] = res['error']
        print('FEM failed:', res['error'])

    # ---- 与代理预测对比 ----
    pred, tol = {}, {}
    if os.path.exists(report_path):
        try:
            rep = json.load(open(report_path))
            pred = rep.get('selected_prediction', {}) or {}
            tol = rep.get('tolerance', {}) or {}
        except Exception as e:
            print('WARN: cannot read report %s : %s' % (report_path, e))

    if out['fem'] and pred:
        print('\n%-14s %16s %16s %12s %8s' % ('target', 'FEM', 'surrogate', 'rel_dev', 'tol'))
        print('-' * 70)
        all_ok = True
        for k in TARGET_KEYS:
            if k not in out['fem'] or k not in pred:
                continue
            fem_v = out['fem'][k]
            sur_v = float(pred[k])
            rel = abs(fem_v - sur_v) / max(abs(fem_v), 1e-12)
            out['surrogate'][k] = sur_v
            out['rel_dev'][k] = rel
            flag = ''
            if k in tol:
                ok = rel <= float(tol[k])
                out['tolerance'][k] = float(tol[k])
                out['pass'][k] = bool(ok)
                flag = 'OK' if ok else 'OVER'
                all_ok = all_ok and ok
            print('%-14s %16.6e %16.6e %11.2f%% %8s'
                  % (k, fem_v, sur_v, rel * 100, flag))
        if tol:
            out['all_pass'] = bool(all_ok)
            print('\nClosed-loop verdict: %s'
                  % ('ALL within tolerance box' if all_ok else
                     'SOME exceed tolerance -> surrogate extrapolates here; '
                     'consider adding (params, FEM) to dataset and retraining'))

    # ---- 落盘，便于 GUI 跑完后查看 ----
    try:
        rp = RUN_CONFIG['result_path']
        d = os.path.dirname(rp)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        json.dump(out, open(rp, 'w'), indent=2)
        print('\nSaved: %s' % rp)
    except Exception as e:
        print('WARN: cannot save result json: %s' % e)


# 在 noGUI 与 GUI(Run Script) 下都会执行
main()

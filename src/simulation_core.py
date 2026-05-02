# -*- coding: utf-8 -*-
# 手性蜂窝仿真核心函数 — Abaqus 2024 / Python 3.10
# 供 main_workflow.py 和 dataset_worker.py 调用

import glob
import os
import sys

try:
    _src = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _src = os.path.abspath('.')
# 检测是否在项目根目录运行（src/ 子目录存在）
_src_src = os.path.join(_src, 'src')
if os.path.isdir(_src_src):
    _src = _src_src
if _src not in sys.path:
    sys.path.insert(0, _src)

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import *
import numpy as np
from modeling import assemble_cells


def _cleanup_job_files(job_name, sample_id, keep_cae=False):
    """
    清理 Abaqus 求解生成的中间文件。

    删除 Job-Tr-chiral-{id}.* 所有求解文件（odb, stt, mdl, com, msg, log 等）。
    当 keep_cae=False 时额外清理 chiral-Tr-{id}*.cae/.jnl
    （包含失败快照 chiral-Tr-{id}_failed.cae）。
    """
    cwd = os.getcwd()

    # 求解器输出文件
    for f in glob.glob(os.path.join(cwd, f'{job_name}.*')):
        try:
            os.remove(f)
        except OSError:
            pass

    # 不需要保留 CAE 时，清理 CAE/JNL（含失败快照）
    if not keep_cae:
        for f in glob.glob(os.path.join(cwd, f'chiral-Tr-{sample_id}*.*')):
            try:
                os.remove(f)
            except OSError:
                pass


def run_simulation(rr, tt, sample_id, x_number=7, y_number=7, l=10, h=20,
                   memory_pct=30, num_cpus=8, scratch_dir=None, save_cae=False):
    """
    运行单次手性蜂窝仿真，完成后自动提交作业并执行后处理。

    参数:
        rr: ndarray (x_number, y_number), 胞元半径 [2, 3]
        tt: ndarray (x_number, y_number), 胞元壁厚 {1, 2}
        sample_id: int, 算例编号
        x_number, y_number: 网格数量
        l, h: 胞元边长和拉伸高度
        memory_pct: Abaqus 作业内存百分比
        save_cae: 成功时是否保留 .cae 文件

    返回:
        dict: {E_eff_GPa, poisson, mass}  — 成功
              {mass} 或 {mass, error}      — 失败（求解/后处理异常时自动保存 CAE 快照）
    """
    Mdb()

    # 材料属性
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

    # 逐胞元赋予壳截面
    f = p.faces
    tol = 0.01
    for i in range(x_number):
        for j in range(y_number):
            faces = f.getByBoundingBox(
                l * i - tol, l * j - tol, -1,
                l * (i + 1) + tol, l * (j + 1) + tol, h + 1)
            region = p.Set(faces=faces, name=f'Set-{i}-{j}')
            thickness = tt[i, j]
            mdb.models['Model-1'].HomogeneousShellSection(
                name=f'Section-{i}-{j}',
                preIntegrate=OFF, material='fw', thicknessType=UNIFORM,
                thickness=thickness, thicknessField='', nodalThicknessField='',
                idealization=NO_IDEALIZATION, poissonDefinition=DEFAULT,
                thicknessModulus=None, temperature=GRADIENT, useDensity=OFF,
                integrationRule=SIMPSON, numIntPts=5)
            p.SectionAssignment(
                region=region, sectionName=f'Section-{i}-{j}',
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

    # 质量（建模阶段即计算，方便失败时也能返回）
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
            name=f'H-Output-{label}', createStepName='Step-1',
            variables=('U1', 'U2', 'U3', 'UR1', 'UR2', 'UR3',
                       'COOR1', 'COOR2', 'COOR3', 'RF1', 'RF2', 'RF3'),
            region=sets[region_name], sectionPoints=DEFAULT, rebar=EXCLUDE)
    mdb.models['Model-1'].HistoryOutputRequest(
        name='H-Output-energy', createStepName='Step-1',
        variables=('ALLSE',), region=MODEL, sectionPoints=DEFAULT, rebar=EXCLUDE)

    # 接触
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

    # 载荷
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
    job_name = f'Job-Tr-chiral-{sample_id}'
    job_scratch = scratch_dir if scratch_dir else ''
    if job_scratch:
        os.makedirs(job_scratch, exist_ok=True)
    mdb.Job(name=job_name, model='Model-1', description='', type=ANALYSIS,
            explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE,
            echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF,
            userSubroutine='', scratch=job_scratch, resultsFormat=ODB,
            multiprocessingMode=THREADS, numCpus=num_cpus, numDomains=num_cpus,
            numGPUs=0,
            memory=memory_pct, memoryUnits=PERCENTAGE,
            getMemoryFromAnalysis=True)

    # ---- 提交求解 + 后处理 + 文件清理 ----
    job = mdb.jobs[job_name]
    failed = False
    error_msg = ''

    try:
        job.submit(consistencyChecking=OFF)
        job.waitForCompletion()

        # 后处理
        o2 = session.openOdb(name=f'{job_name}.odb')
        s1 = o2.steps['Step-1']

        tol_pos = 0.1
        x_max = x_number * l
        y_max = y_number * l
        rightside, downside, upside = [], [], []

        assembly_region = s1.historyRegions['Assembly ASSEMBLY']
        energy = assembly_region.historyOutputs['ALLIE'].data[-1][1]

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
            print(f'[{sample_id}] 未找到右边界节点')
            o2.close()
            failed = True
            error_msg = '未找到右边界节点'
        else:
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

            # 成功：清理求解文件，按 save_cae 决定是否保留 CAE
            if save_cae:
                mdb.saveAs(f'chiral-Tr-{sample_id}')
            _cleanup_job_files(job_name, sample_id, keep_cae=save_cae)
            return {'E_eff_GPa': E_eff_GPa, 'poisson': poisson, 'mass': mass, 'strain_energy':energy}

    except Exception as e:
        failed = True
        error_msg = str(e)
        print(f'[{sample_id}] 仿真/后处理异常: {error_msg}')

    # ---- 失败处理：保存 CAE 快照 → 仅清理求解文件，保留快照 ----
    try:
        mdb.saveAs(f'chiral-Tr-{sample_id}_failed')
    except Exception:
        pass
    _cleanup_job_files(job_name, sample_id, keep_cae=True)

    result = {'mass': mass}
    if error_msg:
        result['error'] = error_msg
    return result

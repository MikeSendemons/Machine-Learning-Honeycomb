# -*- coding: utf-8 -*-
# 完整运行n个算例的建模、分析与后处理，建模胞元类型为___，遵照python2.7语法规范，abaqus版本为2021。

from abaqus import *
from abaqusConstants import *

# 设置窗口视图
session.Viewport(name='Viewport: 1', origin=(0.0, 0.0), width=219.837509155273, 
    height=135.457412719727)
session.viewports['Viewport: 1'].makeCurrent()
session.viewports['Viewport: 1'].maximize()
session.viewports['Viewport: 1'].partDisplay.geometryOptions.setValues(referenceRepresentation=ON)

from caeModules import *
from driverUtils import *
from math import *
import numpy as np
from modeling import *


#设置工作目录
'''
import os
os.chdir(r"E:\abaqus_library\honeycombs\trial2")
'''

#设置胞元参数：胞元边长,X方向个数,y方向个数,厚度
x_number=11  
y_number=11
l=10
h=20
space_volume=l*l*h

#进行n次随机蜂窝计算
n=1

use_mass_scaling = True  # 设为 False 可关闭质量缩放，用于对比


for count in range(0,n):
    rr=np.random.rand(x_number, y_number)+2 #生成n个随机数，范围在2-3之间，作为胞元的半径
    tt=np.random.choice([1, 2], size=(x_number, y_number)) #胞元的厚度1mm或2mm
    center=x_number//2 
    
    Mdb()
   #创建材料属性
    mdb.models['Model-1'].Material(name='fw')
    mdb.models['Model-1'].materials['fw'].Elastic(table=((80.0, 0.4), ))
    mdb.models['Model-1'].materials['fw'].Density(table=((1.2e-9, ), ))

    #进行建模
    #草图绘制
    part_name='Part-1'
    s = mdb.models['Model-1'].ConstrainedSketch(name='__profile__', sheetSize=100.0)
    g, v, d, c = s.geometry, s.vertices, s.dimensions, s.constraints
    s.setPrimaryObject(option=STANDALONE)
    
    # 调用modeling模块，获取全局坐标下所有胞元的几何数据（包括边界信息）
    all_lines, all_sp_lines, all_arches, all_circles, all_ellipses, cell_boundaries = assemble_cells(x_number, y_number, l, rr, tt, center_offset=True)

    # 绘制所有直线段
    if all_lines:
        for linegroup in all_lines:
            # linegroup 是一条直线段的两个端点 [(x1,y1), (x2,y2)]
            p1 = linegroup[0]
            p2 = linegroup[1]
            s.Line(point1=p1, point2=p2)
    
    # 绘制所有圆弧
    if all_arches:
        for arch in all_arches:
            # arch 是一个字典 {'start': (x1,y1), 'end': (x2,y2), 'tangent': (vx,vy)}
            s.ArcByStartEndTangent(point1=arch['start'], point2=arch['end'], vector=arch['tangent'])

    p = mdb.models['Model-1'].Part(name=part_name, dimensionality=THREE_D,
        type=DEFORMABLE_BODY)
    p = mdb.models['Model-1'].parts[part_name]
    p.BaseShellExtrude(sketch=s, depth=h)
    s.unsetPrimaryObject()
    del mdb.models['Model-1'].sketches['__profile__']

    f = p.faces
    tolerance_gap = 0.01
    for i in range(0,x_number):
        for j in range(0,y_number):
            faces = f.getByBoundingBox(l*i-tolerance_gap, l*j-tolerance_gap, -1, l*(i+1)+tolerance_gap, l*(j+1)+tolerance_gap, h+1)
            region = p.Set(faces=faces, name='Set-{}-{}'.format(i, j))
            thickness = tt[i, j]
            mdb.models['Model-1'].HomogeneousShellSection(name='Section-{}-{}'.format(i, j),
                preIntegrate=OFF, material='fw', thicknessType=UNIFORM,
                thickness=thickness, thicknessField='', nodalThicknessField='',
                idealization=NO_IDEALIZATION, poissonDefinition=DEFAULT,
                thicknessModulus=None, temperature=GRADIENT, useDensity=OFF,
                integrationRule=SIMPSON, numIntPts=5)
            p.SectionAssignment(region=region, sectionName='Section-{}-{}'.format(i, j), offset=0.0,
                offsetType=MIDDLE_SURFACE, offsetField='',
                thicknessAssignment=FROM_SECTION)

    try:
        p = mdb.models['Model-1'].parts[part_name]
        p.RemoveRedundantEntities(vertexList  = p.vertices, edgeList = p.edges)
    except:
        pass


    #装配
    a = mdb.models['Model-1'].rootAssembly
    a.DatumCsysByDefault(CARTESIAN)
    p = mdb.models['Model-1'].parts[part_name]
    a.Instance(name='Part-1', part=p, dependent=ON)

    # 计算总质量
    model = mdb.models['Model-1']
    assy = model.rootAssembly

    mp = assy.getMassProperties(useMesh=True)
    mass = mp['mass']
    com = mp['centerOfMass']
    volume = mp['volume']

  
    #建立数据点坐标集
    a = mdb.models['Model-1'].rootAssembly
    v1 = a.instances['Part-1'].vertices
    verts1 = v1.getByBoundingBox(l*x_number,0,0,l*x_number+0.1,l*y_number,h+1)
    verts2 = v1.getByBoundingBox(0,-0.1,0,l*x_number,0.1,h+1)
    verts3 = v1.getByBoundingBox(0,y_number*l-0.1,0,l*x_number,y_number*l+0.1,h+1)

    a.Set(vertices=verts1, name='Right_side')
    a.Set(vertices=verts2, name='down_side')
    a.Set(vertices=verts3, name='up_side')


    #定义分析步
    mdb.models['Model-1'].ExplicitDynamicsStep(name='Step-1', previous='Initial',
        improvedDtMethod=ON)

    # 质量缩放：目标稳定时间增量 5e-7 s，约 4~5 倍加速
    # 小于该值的单元自动增加质量以满足目标
    if use_mass_scaling:
        mdb.models['Model-1'].steps['Step-1'].setValues(
            massScaling=((GLOBAL, MODEL, SEMI_AUTOMATIC, YES, 5e-07, 0, 0, 0), ))
    
    #定义历史输出请求
    regionDef1=mdb.models['Model-1'].rootAssembly.sets['Right_side']
    regionDef2=mdb.models['Model-1'].rootAssembly.sets['down_side']
    regionDef3=mdb.models['Model-1'].rootAssembly.sets['up_side']
    mdb.models['Model-1'].HistoryOutputRequest(name='H-Output-right',
        createStepName='Step-1', variables=('U1', 'U2', 'U3', 'UR1', 'UR2', 'UR3',
        'COOR1', 'COOR2', 'COOR3', 'RF1', 'RF2', 'RF3'), region=regionDef1, sectionPoints=DEFAULT,
        rebar=EXCLUDE)
    mdb.models['Model-1'].HistoryOutputRequest(name='H-Output-down',
        createStepName='Step-1', variables=('U1', 'U2', 'U3', 'UR1', 'UR2', 'UR3',
        'COOR1', 'COOR2', 'COOR3', 'RF1', 'RF2', 'RF3'), region=regionDef2, sectionPoints=DEFAULT,
        rebar=EXCLUDE)
    mdb.models['Model-1'].HistoryOutputRequest(name='H-Output-up',
        createStepName='Step-1', variables=('U1', 'U2', 'U3', 'UR1', 'UR2', 'UR3',
        'COOR1', 'COOR2', 'COOR3', 'RF1', 'RF2', 'RF3'), region=regionDef3, sectionPoints=DEFAULT,
        rebar=EXCLUDE)
    mdb.models['Model-1'].HistoryOutputRequest(name='H-Output-energy', 
        createStepName='Step-1', variables=('ALLSE',), region=MODEL, 
        sectionPoints=DEFAULT, rebar=EXCLUDE)
        
    

    # 接触设置 - 避免穿模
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
        stepName='Initial', assignments=((GLOBAL, SELF, 'IntProp-1'), ))



    #定义载荷
    mdb.models['Model-1'].TabularAmplitude(name='Amp-1', timeSpan=STEP, 
        smooth=SOLVER_DEFAULT, data=((0.0, 0.0), (1.0, 1.0)))
    a = mdb.models['Model-1'].rootAssembly
    e1 = a.instances['Part-1'].edges
    edges1 = e1.getByBoundingBox(0,0,-0.1,0,y_number*l,h+0.1) #立方体选取边界点
    edges4 = e1.getByBoundingBox(l*x_number,0,0,l*x_number+0.1,l*y_number,h+1)

    region = a.Set(edges=edges1, name='Set-3')
    mdb.models['Model-1'].DisplacementBC(name='BC-1', createStepName='Step-1', 
        region=region, u1=0.0, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0, 
        amplitude=UNSET, fixed=OFF, distributionType=UNIFORM, fieldName='', 
        localCsys=None)

    region = a.Set(edges=edges4, name='Set-4')
    mdb.models['Model-1'].DisplacementBC(name='BC-2', createStepName='Step-1', 
        region=region, u1=-10.0, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0, 
        amplitude='Amp-1', fixed=OFF, distributionType=UNIFORM, fieldName='', 
        localCsys=None)


    #划分网格
    p = mdb.models['Model-1'].parts['Part-1']
    f = p.faces
    pickedRegions = f[0:]
    p.seedPart(size=1, deviationFactor=0.1, minSizeFactor=0.1)
    p = mdb.models['Model-1'].parts['Part-1']
    p.generateMesh()

    all_faces_set = p.Set(name='AllFaces', faces=pickedRegions)

    elemType1 = mesh.ElemType(elemCode=S4R, elemLibrary=EXPLICIT, 
        secondOrderAccuracy=OFF, hourglassControl=DEFAULT)
    elemType2 = mesh.ElemType(elemCode=S3R, elemLibrary=EXPLICIT)

    p.setElementType(regions=all_faces_set, elemTypes=(elemType1, elemType2))
    a = mdb.models['Model-1'].rootAssembly
    a.regenerate()


    #定义作业
    mdb.Job(name='Job-Tr-chiral-'+str(count), model='Model-1', description='', type=ANALYSIS, 
        atTime=None, waitMinutes=0, waitHours=0, queue=None, memory=90, 
        memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True, 
        explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, echoPrint=OFF, 
        modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, userSubroutine='', 
        scratch='', resultsFormat=ODB,  
        multiprocessingMode=MPI, numCpus=4, numDomains=4, numGPUs=0)
    

    #文件保存路径
    mdb.saveAs('chiral-Tr-'+str(count))
    job = mdb.jobs['Job-Tr-chiral-'+str(count)]

    job.submit(consistencyChecking=OFF)
    job.waitForCompletion()
    print('Job-Tr-chiral-{} is finished'.format(count))
    o2 = session.openOdb(name='Job-Tr-chiral-'+str(count)+'.odb')
    session.viewports['Viewport: 1'].setValues(displayedObject=o2)
    s1 = o2.steps['Step-1']
    f1 = o2.steps['Step-1'].frames[-1]

    # 计算能量

    #whole_model_region = s1.historyRegions['Whole Model']
    #energy = whole_model_region.historyOutputs['ALLCCE'].values

    # 根据初始坐标（历史输出中第0步的COOR1/COOR2）分类节点
    tol = 0.1
    x_max = x_number * l
    y_max = y_number * l
    rightside_node_history_list = []
    downside_node_history_list = []
    upside_node_history_list = []
    for name in s1.historyRegions.keys():
        if "Node PART-1." in name:
            region = s1.historyRegions[name]
            # 取第0步（初始步）的坐标，此时节点尚未变形
            coor1_0 = region.historyOutputs['COOR1'].data[0][1]
            coor2_0 = region.historyOutputs['COOR2'].data[0][1]
            if abs(coor1_0 - x_max) < tol:
                rightside_node_history_list.append(region)
            elif abs(coor2_0) < tol:
                downside_node_history_list.append(region)
            elif abs(coor2_0 - y_max) < tol:
                upside_node_history_list.append(region)

    # 右边界位移 U1 和支反力 RF1（用于计算等效拉压刚度）
    U1_all_right = []
    RF1_all = []
    for region in rightside_node_history_list:
        u1 = region.historyOutputs['U1'].data[-1][1]
        rf1 = region.historyOutputs['RF1'].data[-1][1]
        U1_all_right.append(u1 / (l * x_number)) # 为比刚度计算进行归一化
        RF1_all.append(rf1)
    U1_all_right = np.array(U1_all_right)
    RF1_all = np.array(RF1_all)

    # 下边界和上边界的 y 方向位移 U2（用于计算 y 方向应变）
    U2_down = []
    U2_up = []
    for region in downside_node_history_list:
        u2 = region.historyOutputs['U2'].data[-1][1]
        U2_down.append(u2)
    for region in upside_node_history_list:
        u2 = region.historyOutputs['U2'].data[-1][1]
        U2_up.append(u2)
    U2_down = np.array(U2_down)
    U2_up = np.array(U2_up)

    # 计算 x 方向应变：右边界平均 U1 / 初始长度 (x_number * l)
    epsilon_x = np.mean(U1_all_right) / (x_number * l)

    # 计算 y 方向应变：(上边界平均 U2 - 下边界平均 U2) / 初始高度 (y_number * l)
    epsilon_y = (np.mean(U2_up) - np.mean(U2_down)) / (y_number * l)

    # 计算泊松比 = -(y方向应变 / x方向应变)
    if abs(epsilon_x) > 1e-12:
        possion_ratio = -epsilon_y / epsilon_x
    else:
        possion_ratio = 0.0

    # 计算等效拉压刚度
    A = U1_all_right.reshape(-1, 1)  # 位移作为 X
    k = np.linalg.lstsq(A, RF1_all, rcond=None)[0][0]
    k_bar = k / space_volume  # 等效刚度除以胞元体积，得到单位体积刚度

    print('Total mass for Job-Tr-chiral-{}: {}'.format(count, mass))


    with open('final_data_output.csv', 'a') as f:
        if(count==0):
            f.write('number,k_bar/Gpa.cm^3.g^-1,possion_ratio,energy/J\n')
        f.write("%s" % (count))
        f.write(', %s' % (k_bar))
        f.write(', %s' % (possion_ratio))
        #f.write(', %s' % (energy))
        f.write('\n')

    o2.close

# -*- coding: mbcs -*-
#
# Abaqus/CAE Release 2024 replay file
# Internal Version: 2023_09_21-20.55.25 RELr426 190762
# Run by dolin on Thu Apr 30 19:26:05 2026
#

# from driverUtils import executeOnCaeGraphicsStartup
# executeOnCaeGraphicsStartup()
#: Executing "onCaeGraphicsStartup()" in the site directory ...
from abaqus import *
from abaqusConstants import *
session.Viewport(name='Viewport: 1', origin=(1.16602, 1.16319), width=171.637, 
    height=115.389)
session.viewports['Viewport: 1'].makeCurrent()
from driverUtils import executeOnCaeStartup
executeOnCaeStartup()
execfile('main_workflow.py', __main__.__dict__)
#: A new model database has been created.
#: The model "Model-1" has been created.
session.viewports['Viewport: 1'].setValues(displayedObject=None)
#: The interaction property "IntProp-1" has been created.
#: The interaction "Int-1" has been created.
#: Model: E:/mp/src/Job-Tr-chiral-0.odb
#: Number of Assemblies:         1
#: Number of Assembly instances: 0
#: Number of Part instances:     1
#: Number of Meshes:             1
#: Number of Element Sets:       125
#: Number of Node Sets:          127
#: Number of Steps:              1
#: The model database has been saved to "E:\mp\src\chiral-Tr-0.cae".
#: [0] E_eff = 0.0000 GPa, Poisson = -0.2419, Mass = 0.0002 t
print('RT script done')
#: RT script done

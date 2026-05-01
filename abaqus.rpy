# -*- coding: mbcs -*-
#
# Abaqus/CAE Release 2024 replay file
# Internal Version: 2023_09_21-20.55.25 RELr426 190762
# Run by dolin on Fri May  1 00:58:36 2026
#

# from driverUtils import executeOnCaeGraphicsStartup
# executeOnCaeGraphicsStartup()
#: Executing "onCaeGraphicsStartup()" in the site directory ...
from abaqus import *
from abaqusConstants import *
session.Viewport(name='Viewport: 1', origin=(1.45752, 1.45833), width=214.547, 
    height=144.667)
session.viewports['Viewport: 1'].makeCurrent()
from driverUtils import executeOnCaeStartup
executeOnCaeStartup()
execfile('src/test_path.py', __main__.__dict__)
#: === PATH DIAGNOSTIC ===
#: CWD: E:\mp
#: Has __file__: False
#: src/ exists: True
#: sys.path:
#:    C:\SIMULIA\EstProducts\2024\win_b64\code\bin
#:    C:\SIMULIA\EstProducts\2024\win_b64\code\python3.10\lib
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib\site-packages
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib\site-packages\win32
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib\site-packages\win32\lib
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib\site-packages\Pythonwin
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\DLLs
#:    E:\mp
#:    C:\SIMULIA\EstProducts\2024
#:    C:\SIMULIA\EstProducts\2024\win_b64
#:    C:\SIMULIA\EstProducts\2024\win_b64\code
#:    C:\SIMULIA\EstProducts\2024\win_b64\code\bin
#:    C:\SIMULIA\EstProducts\2024\win_b64\code\bin\SMAExternal
#:    C:\SIMULIA\EstProducts\2024\win_b64\CAEresources
#:    C:\SIMULIA\EstProducts\2024\win_b64\SMA
#:    C:\SIMULIA\EstProducts\2024\win_b64\code\bin\python310.zip
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib\site-packages\win32
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib\site-packages\win32\lib
#:    C:\SIMULIA\EstProducts\2024\win_b64\tools\SMApy\python3.10\lib\site-packages\Pythonwin
#:    .
#: === END ===
print('RT script done')
#: RT script done

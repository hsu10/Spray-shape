"""
路径引导模块。

本文件夹的脚本依赖上级目录 (cs_simulation) 的仿真模块(read_parameters/creat_geometry/
simulationCore_2d ...)和 Parameter.ini, 而那些模块用相对路径读配置。
所以每个脚本在 import 仿真模块**之前**先写:

    from _paths import OUT

它会:
  1. 把上级目录加入 sys.path  -> import read_parameters 等能成功
  2. chdir 到上级目录          -> Parameter.ini 能被读到
  3. 提供 OUT 绝对路径         -> 图和轨迹存回本文件夹, 不污染项目根目录

(legacy/ 里的旧脚本用 legacy/_paths.py, 它们的输出和模型留在 legacy/ 下。)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                 # cs_simulation: 仿真模块 + Parameter.ini
OUT = os.path.join(HERE, "outputs")          # 图 / 动画 / 轨迹
START_DIR = os.getcwd()                      # 启动脚本时所在的目录: 命令行里给的相对路径(如 --stl)按它解析

os.makedirs(OUT, exist_ok=True)

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)   # 仿真模块用 os.getcwd() 找 Parameter.ini

"""
路径引导模块(legacy 文件夹专用)。

本文件夹的脚本依赖 cs_simulation 的仿真模块(read_parameters/creat_geometry/
simulationCore_2d ...)和 Parameter.ini, 而那些模块用相对路径读配置。
所以每个脚本在 import 仿真模块**之前**先写:

    from _paths import OUT, MODELS

它会:
  1. 把 cs_simulation 加入 sys.path -> import read_parameters 等能成功
  2. chdir 到 cs_simulation         -> Parameter.ini 能被读到
  3. 提供 OUT / MODELS 绝对路径     -> 图和模型存回 legacy 文件夹, 不和新脚本的输出混在一起

和上一级的 _paths.py 的区别: 这里往上两级才是 cs_simulation (shape_control/legacy -> shape_control -> cs_simulation)。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # cs_simulation: 仿真模块 + Parameter.ini
OUT = os.path.join(HERE, "outputs")            # 图 / 动画
MODELS = os.path.join(HERE, "models")          # 训练好的模型

os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)   # 仿真模块用 os.getcwd() 找 Parameter.ini

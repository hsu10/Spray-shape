"""
比较不同入射角对 2D 冷喷涂沉积结果的影响。

对每个入射角, 喷嘴固定在离原点距离 abstand 处、以极角 angle 摆放并朝原点喷涂,
跑完整仿真后提取最终涂层表面 (sim.substrat_deko), 并排对比:
  上图 - 各角度的最终涂层表面轮廓
  下图 - 各角度相对原始基体的涂层厚度 (deko_y - substrat_y)

用法(在本目录下):
  python compare_incidence_angles.py
结果图保存为 compare_incidence_angles.png
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import os
import matplotlib
matplotlib.use("Agg")  # 无界面后端, 避免 plt.show() 阻塞; 想交互显示可删掉这行

import numpy as np
import matplotlib.pyplot as plt

import read_parameters
import creat_geometry
import get_nozzle_trajectory
import simulationCore_2d

PARAMETER_FILE = "Parameter.ini"
ABSTAND = 30                       # 喷嘴到原点的距离(喷距), 与主脚本一致
ANGLES_DEG = [15, 30, 45, 60]      # 想对比的入射角(度), 按需修改
REPEAT_TIMES = 10                  # 喷涂次数, 调大涂层更厚、对比更明显
OUTFILE = os.path.join(OUT, "compare_incidence_angles.png")


def run_one(angle_deg):
    """用给定入射角跑一遍仿真, 返回 (涂层x, 涂层z, 基体z)。"""
    angle = np.deg2rad(angle_deg)
    parameter = read_parameters.parameters(PARAMETER_FILE)  # 每次读全新参数
    parameter.repeat_parameter = np.array(
        [REPEAT_TIMES, ABSTAND * np.sin(angle), ABSTAND * np.cos(angle), -angle]
    )
    geometry = creat_geometry.substrat_geometry(parameter)
    nozzle_pos = get_nozzle_trajectory.nozzle_trajectory(parameter, geometry)
    sim = simulationCore_2d.simulation_2d(parameter, nozzle_pos, geometry)
    sim.simulation_start_simple()
    return (
        sim.substrat_deko[:, 0].copy(),
        sim.substrat_deko[:, 1].copy(),
        sim.substrat[:, 1].copy(),
    )


def main():
    results = {}
    z_base_ref = None
    x_ref = None
    for a in ANGLES_DEG:
        print(f"[run] incidence angle = {a} deg ...", flush=True)
        x, z_surf, z_base = run_one(a)
        results[a] = (x, z_surf)
        if z_base_ref is None:
            z_base_ref, x_ref = z_base, x
        print(f"      max coating height = {(z_surf - z_base).max():.4f} mm", flush=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    cmap = plt.cm.viridis(np.linspace(0, 0.85, len(ANGLES_DEG)))

    for c, a in zip(cmap, ANGLES_DEG):
        x, z_surf = results[a]
        ax1.plot(x, z_surf, color=c, label=f"{a} deg")
        ax2.plot(x, z_surf - z_base_ref, color=c, label=f"{a} deg")

    ax1.plot(x_ref, z_base_ref, "k--", lw=1, label="substrat (base)")
    ax1.set_ylabel("Z / mm")
    ax1.set_title("Final coating surface vs incidence angle")
    ax1.legend(title="incidence")
    ax1.axis("equal")

    ax2.set_xlabel("X / mm")
    ax2.set_ylabel("coating thickness / mm")
    ax2.set_title("Coating thickness (surface - base)")
    ax2.legend(title="incidence")

    fig.tight_layout()
    fig.savefig(OUTFILE, dpi=140)
    print(f"[done] saved -> {OUTFILE}", flush=True)


if __name__ == "__main__":
    main()

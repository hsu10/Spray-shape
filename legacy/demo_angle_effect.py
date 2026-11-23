"""
纯入射角效应演示: 喷嘴固定在同一位置(正上方 x=0), 只改变入射角(orientation),
各喷同样多遍, 对比最终涂层剖面。入射角越斜 -> 沉积效率越低 -> 涂层越低矮/铺散。
输出: demo_angle_effect.png
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import read_parameters, creat_geometry, get_nozzle_trajectory, simulationCore_2d

ANGLES_DEG = [0, 20, 40, 60, 75]   # 入射角(度)
N_PASSES = 120                     # 每个角度喷多少遍
NOZZLE_X, NOZZLE_Y = 0.0, 10.0     # 喷嘴固定位置


def deposit(s, p, pose, j):
    ci, sa, na, dist, idx, npos = s.find_array_simple(pose)
    if ci.shape[0] < 2 or idx[1] <= idx[0]:
        return
    piN = s.rotaion_2(np.vstack((ci[:, 0] - pose[0], ci[:, 1] - pose[1])), pose[2])
    xr = s._rescale_nozzle_x(piN, s.nozz_r)
    md, _ = s.mass_distribution_2(xr)
    angle = np.pi / 2 - np.abs(na - sa)
    contour = s.substrat_deko[idx[0]:idx[1], 1] - s.substrat[idx[0]:idx[1], 1]
    a1 = s.get_deposition_correction_array(contour)
    if j <= p.modell_critical_time:
        a1 = a1 * p.modell_multi_before_critical_time
    a1 = a1 * np.tanh((j - p.modell_critical_time) / max(abs(p.modell_a_1_rescale), 1e-9))
    de = s.calculat_deposition_efficiency(angle, a1)
    mi = de * md * p.modell_a
    mi = s.rotaion(np.vstack((np.zeros(mi.shape[0]), mi)), -pose[2])
    add = mi[1, :]
    if np.all(np.isfinite(add)):
        s.substrat_deko[idx[0]:idx[1], 1] += add


def run_angle(angle_deg):
    p = read_parameters.parameters("Parameter.ini")
    a = np.deg2rad(30); p.repeat_parameter = np.array([1, 30*np.sin(a), 30*np.cos(a), -a])
    g = creat_geometry.substrat_geometry(p)
    n = get_nozzle_trajectory.nozzle_trajectory(p, g)
    s = simulationCore_2d.simulation_2d(p, n, g)
    s.substrat_deko = s.substrat.copy()
    orient = np.deg2rad(angle_deg)
    pose = np.array([NOZZLE_X, NOZZLE_Y, orient])
    for j in range(N_PASSES):
        deposit(s, p, pose, j)
    x = s.substrat[:, 0]
    h = s.substrat_deko[:, 1] - s.substrat[:, 1]
    return x, h


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    cmap = plt.cm.plasma(np.linspace(0, 0.85, len(ANGLES_DEG)))
    peaks = []
    for c, deg in zip(cmap, ANGLES_DEG):
        x, h = run_angle(deg)
        peaks.append(h.max())
        ax1.plot(x, h, color=c, lw=2, label=f"{deg}°  (peak={h.max():.3f})")
        print(f"incidence {deg:>2}deg -> peak {h.max():.4f} mm", flush=True)

    ax1.set_xlabel("X / mm"); ax1.set_ylabel("coating height / mm")
    ax1.set_title(f"Same nozzle position, only incidence angle varies ({N_PASSES} passes)")
    ax1.legend(title="incidence angle")

    ax2.plot(ANGLES_DEG, peaks, "o-", color="tab:red")
    ax2.set_xlabel("incidence angle / deg"); ax2.set_ylabel("peak coating height / mm")
    ax2.set_title("Peak height vs incidence angle")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "demo_angle_effect.png"), dpi=140)
    print(f"[done] saved -> {os.path.join(OUT, 'demo_angle_effect.png')}", flush=True)


if __name__ == "__main__":
    main()

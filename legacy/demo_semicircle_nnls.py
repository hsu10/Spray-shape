"""
决定性证明: 用"细喷斑 + 非负最小二乘(NNLS)反卷积"直接算出喷涂计划, 做出真半圆。

原理: 涂层 ≈ Σ_p w_p · footprint_p   (各喷嘴位置 p 的喷斑按权重 w_p 叠加)
      -> 已知目标半圆, 解 w_p >= 0 (每个位置喷多少) 就是个 NNLS 问题, 秒解且最优。
这不是 RL(闭环策略), 而是"针对单一目标形状求最优喷涂计划"的正确工具。
输出: demo_semicircle_nnls.png
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

import read_parameters, creat_geometry, get_nozzle_trajectory, simulationCore_2d

DOMAIN = 15.0
R, H = 6.0, 0.25
NOZZLE_R = 2.0
N_POS = 61                     # 候选喷嘴位置数
BASIS_PASSES = 4               # 每个基向量用几遍喷涂(避开单遍的 tanh 斜坡噪声)


def build_sim():
    p = read_parameters.parameters("Parameter.ini")
    p.bound[0], p.bound[1] = -DOMAIN, DOMAIN
    p.nozzle_r = NOZZLE_R
    a = np.deg2rad(30); p.repeat_parameter = np.array([1, 30*np.sin(a), 30*np.cos(a), -a])
    g = creat_geometry.substrat_geometry(p)
    n = get_nozzle_trajectory.nozzle_trajectory(p, g)
    s = simulationCore_2d.simulation_2d(p, n, g)
    s.substrat_deko = s.substrat.copy()
    return s, p


def deposit(s, p, xpos, j):
    pose = np.array([xpos, 10.0, 0.0])   # 垂直向下喷
    ci, sa, na, dist, idx, npos = s.find_array_simple(pose)
    if ci.shape[0] < 2 or idx[1] <= idx[0]:
        return
    piN = s.rotaion_2(np.vstack((ci[:, 0]-xpos, ci[:, 1]-10.0)), 0.0)
    xr = s._rescale_nozzle_x(piN, s.nozz_r); md, _ = s.mass_distribution_2(xr)
    angle = np.pi/2 - np.abs(na - sa)
    contour = s.substrat_deko[idx[0]:idx[1], 1] - s.substrat[idx[0]:idx[1], 1]
    a1 = s.get_deposition_correction_array(contour)
    if j <= p.modell_critical_time: a1 = a1 * p.modell_multi_before_critical_time
    a1 = a1 * np.tanh((j - p.modell_critical_time)/max(abs(p.modell_a_1_rescale), 1e-9))
    de = s.calculat_deposition_efficiency(angle, a1); mi = de*md*p.modell_a
    mi = s.rotaion(np.vstack((np.zeros(mi.shape[0]), mi)), 0.0)
    add = mi[1, :]
    if np.all(np.isfinite(add)): s.substrat_deko[idx[0]:idx[1], 1] += add


def main():
    s0, p0 = build_sim()
    x_full = s0.substrat[:, 0]
    roi = (x_full >= -(R+1)) & (x_full <= (R+1))
    x_roi = x_full[roi]
    target = H*np.sqrt(np.clip(1-(x_roi/R)**2, 0, 1))

    positions = np.linspace(-R, R, N_POS)

    # 1) 建喷斑基: 每个位置在新基体上喷 BASIS_PASSES 遍, 记录剖面
    A = np.zeros((x_roi.size, N_POS))
    for i, xp in enumerate(positions):
        s, p = build_sim()
        for k in range(BASIS_PASSES):
            deposit(s, p, xp, j=100)   # j=100: 越过早期 tanh 斜坡, 取稳定喷斑
        A[:, i] = (s.substrat_deko[roi, 1] - s.substrat[roi, 1])
    print(f"basis built: {A.shape}", flush=True)

    # 2) NNLS 解每个位置的权重(相对喷涂量, >=0)
    w, _ = nnls(A, target)
    predicted = A @ w
    print(f"NNLS predicted rmse (linear model) = {np.sqrt(np.mean((predicted-target)**2)):.4f}", flush=True)

    # 3) 把权重转成真实喷涂计划(轮转执行, 让非线性累积更接近线性预测), 在真实仿真里执行
    passes = np.round(w).astype(int)               # 每个位置喷多少个"基块"
    schedule = []
    for i, cnt in enumerate(passes):
        schedule += [positions[i]] * cnt
    rng = np.random.default_rng(0); rng.shuffle(schedule)   # 打散, 均匀累积
    s, p = build_sim()
    for j, xp in enumerate(schedule):
        for k in range(BASIS_PASSES):
            deposit(s, p, xp, j=j+20)
    real = s.substrat_deko[roi, 1] - s.substrat[roi, 1]
    real_rmse = np.sqrt(np.mean((real-target)**2))
    print(f"REAL nonlinear-sim rmse = {real_rmse:.4f} mm, total passes = {len(schedule)*BASIS_PASSES}", flush=True)

    # 4) 画图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(x_roi, target, "k--", lw=2.5, label="true semicircle target")
    ax1.plot(x_roi, real, "b-", lw=2, label=f"NNLS plan result (rmse={real_rmse:.4f})")
    ax1.fill_between(x_roi, real, alpha=0.2)
    ax1.set_xlabel("X / mm"); ax1.set_ylabel("coating height / mm")
    ax1.set_title(f"Semicircle via fine spot (r={NOZZLE_R}mm) + NNLS deconvolution")
    ax1.legend()

    ax2.bar(positions, w, width=(positions[1]-positions[0])*0.9, color="tab:orange")
    ax2.set_xlabel("nozzle x position / mm"); ax2.set_ylabel("spray weight (relative amount)")
    ax2.set_title("Optimal spray schedule: how much to spray at each position")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "demo_semicircle_nnls.png"), dpi=140)
    print(f"[done] saved -> {os.path.join(OUT, 'demo_semicircle_nnls.png')}", flush=True)


if __name__ == "__main__":
    main()

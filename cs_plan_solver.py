"""
冷喷涂形状规划求解器 (feed-forward, 非 RL)。

- 喷斑基(footprint dictionary)只建一次: 每个候选喷嘴位置的单位喷涂剖面。
- solve(target): 用非负最小二乘(NNLS)求"每个位置喷多少", 毫秒级、最优。
- execute(weights): 在真实(非线性)仿真里按方案喷一遍, 返回实际涂层剖面(用于验证)。

这是"针对已知目标形状求最优喷涂计划"的正确工具; 供监督式模仿学习生成训练数据。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import read_parameters, creat_geometry, get_nozzle_trajectory, simulationCore_2d


class SprayPlanSolver:
    def __init__(self, domain_x=15.0, roi_half=7.0, nozzle_r=2.0,
                 n_positions=61, pos_half=6.0, basis_passes=4):
        self.domain_x = float(domain_x)
        self.roi_half = float(roi_half)
        self.nozzle_r = float(nozzle_r)
        self.basis_passes = int(basis_passes)
        self.positions = np.linspace(-pos_half, pos_half, n_positions)

        s0, _ = self._build_sim()
        x_full = s0.substrat[:, 0]
        self.roi = (x_full >= -self.roi_half) & (x_full <= self.roi_half)
        self.x_roi = x_full[self.roi]
        self._build_basis()

    # ------------------------------------------------------------------ #
    def _build_sim(self):
        p = read_parameters.parameters("Parameter.ini")
        p.bound[0], p.bound[1] = -self.domain_x, self.domain_x
        p.nozzle_r = self.nozzle_r
        a = np.deg2rad(30); p.repeat_parameter = np.array([1, 30*np.sin(a), 30*np.cos(a), -a])
        g = creat_geometry.substrat_geometry(p)
        n = get_nozzle_trajectory.nozzle_trajectory(p, g)
        s = simulationCore_2d.simulation_2d(p, n, g)
        s.substrat_deko = s.substrat.copy()
        return s, p

    @staticmethod
    def _deposit(s, p, xpos, j):
        pose = np.array([xpos, 10.0, 0.0])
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

    def _build_basis(self):
        A = np.zeros((self.x_roi.size, self.positions.size))
        for i, xp in enumerate(self.positions):
            s, p = self._build_sim()
            for k in range(self.basis_passes):
                self._deposit(s, p, xp, j=100)
            A[:, i] = s.substrat_deko[self.roi, 1] - s.substrat[self.roi, 1]
        self.A = A  # (n_roi, n_pos): 每列=一个位置的单位喷斑剖面

    # ------------------------------------------------------------------ #
    def solve(self, target_roi: np.ndarray) -> np.ndarray:
        """给定目标剖面(在 self.x_roi 上), 返回各位置喷涂权重 w>=0。"""
        w, _ = nnls(self.A, np.asarray(target_roi, dtype=float))
        return w

    def predict_linear(self, w: np.ndarray) -> np.ndarray:
        """线性模型预测剖面(快速, 不跑仿真)。"""
        return self.A @ np.asarray(w, dtype=float)

    def execute(self, w: np.ndarray, shuffle=True, seed=0) -> np.ndarray:
        """按权重在真实非线性仿真里喷一遍, 返回实际涂层剖面。"""
        passes = np.round(np.asarray(w, dtype=float)).astype(int)
        schedule = []
        for i, cnt in enumerate(passes):
            schedule += [self.positions[i]] * int(max(cnt, 0))
        if shuffle:
            np.random.default_rng(seed).shuffle(schedule)
        s, p = self._build_sim()
        for j, xp in enumerate(schedule):
            for k in range(self.basis_passes):
                self._deposit(s, p, xp, j=j+20)
        return s.substrat_deko[self.roi, 1] - s.substrat[self.roi, 1]

    @staticmethod
    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


if __name__ == "__main__":
    # 自检: 解一个半圆
    solver = SprayPlanSolver()
    R, H = 6.0, 0.25
    target = H * np.sqrt(np.clip(1 - (solver.x_roi / R) ** 2, 0, 1))
    w = solver.solve(target)
    lin = solver.predict_linear(w)
    real = solver.execute(w)
    print(f"basis {solver.A.shape}, positions {solver.positions.size}")
    print(f"linear rmse={solver.rmse(lin, target):.4f}  real-sim rmse={solver.rmse(real, target):.4f} mm")

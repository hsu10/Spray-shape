"""
冷喷涂 2D 沉积的强化学习环境 (Gymnasium)。

目标: 通过控制喷嘴 [x 位置, 入射角], 在平面基体上喷出一个指定的目标横截面形状
      (默认: 半圆柱横截面 = 半椭圆), 使最终涂层剖面尽量贴合目标。

设计要点
--------
- 不修改项目核心文件: 环境内部持有一个 simulationCore_2d.simulation_2d 实例,
  每个 RL step 复用它的方法喷一遍 (等价于 simulation_start_simple 循环体的一次迭代)。
- 状态 (observation): 当前涂层高度剖面 + 目标剖面 + 剩余步数比例。
- 动作 (action): 连续 [喷嘴 x 位置, 入射角(弧度)]。
- 奖励 (reward): 势能塑形 —— 本步让"当前剖面与目标的均方误差"下降多少 (dense signal)。
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import read_parameters
import creat_geometry
import get_nozzle_trajectory
import simulationCore_2d


class ColdSprayShapeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        parameter_file: str = "Parameter.ini",
        max_steps: int = 300,
        target_half_width: float = 6.0,   # 目标半椭圆的半宽 R (mm); 做大->喷斑相对更细,边缘更贴合
        target_height: float = 0.25,      # 目标峰高 H (mm)
        x_action_range: float = 6.0,      # 喷嘴 x 允许范围 [-r, r]; 匹配目标宽度, 不给"站目标外斜喷"的作弊空间
        orient_action_range: float = 0.6, # 入射角允许范围 [-a, a] (rad, ~34deg); 够用又避免极端斜喷作弊
        curriculum_prob: float = 0.0,     # >0: 训练时以该概率从"半成品目标"开局(课程学习, 教分布式补料)
        nozzle_r: float | None = None,    # 喷斑大小(mm); None=用ini的8mm, 调小->喷斑更细->边缘更锐
        nozzle_y: float = 10.0,           # 喷嘴高度中心 (喷距)
        standoff_range: float = 4.0,      # 喷距可调范围 [ny-r, ny+r]
        dwell_min: float = 0.0,           # 单步喷量(dwell)倍率下限(0=可停喷, 避免被迫过冲)
        dwell_max: float = 2.0,           # 单步喷量(dwell)倍率上限
        obs_points: int = 64,             # 剖面下采样点数
        roi_pad: float = 1.0,             # ROI 在目标两侧的余量 (mm)
        domain_x: float = 15.0,           # 基体域半宽 (mm); 需 > R + 喷斑余量, 否则喷斑溢出边界产生假象
    ):
        super().__init__()
        self.parameter_file = parameter_file
        self.max_steps = int(max_steps)
        self.R = float(target_half_width)
        self.H = float(target_height)
        self.x_range = float(x_action_range)
        self.orient_range = float(orient_action_range)
        self.nozzle_y = float(nozzle_y)
        self.standoff_range = float(standoff_range)
        self.dwell_min = float(dwell_min)
        self.dwell_max = float(dwell_max)
        self.obs_points = int(obs_points)
        self.roi_pad = float(roi_pad)
        self.domain_x = float(domain_x)
        self.curriculum_prob = float(curriculum_prob)
        self.nozzle_r_override = None if nozzle_r is None else float(nozzle_r)

        self._build_sim()

        # ROI: 目标形状所在区域 (下采样固定网格)
        self.x_full = self.sim.substrat[:, 0].copy()
        self.z_base = self.sim.substrat[:, 1].copy()
        lo, hi = -(self.R + self.roi_pad), (self.R + self.roi_pad)
        self.roi_mask = (self.x_full >= lo) & (self.x_full <= hi)
        self.x_roi = self.x_full[self.roi_mask]
        # 下采样索引 (把 ROI 映射到固定 obs_points 维)
        self.samp_idx = np.linspace(0, self.x_roi.size - 1, self.obs_points).astype(int)
        self.x_obs = self.x_roi[self.samp_idx]

        # 目标剖面 (半椭圆 = 半圆柱横截面), 相对基体的高度
        self.target_roi = self.H * np.sqrt(np.clip(1.0 - (self.x_roi / self.R) ** 2, 0.0, 1.0))
        self.target_obs = self.target_roi[self.samp_idx]

        # 动作空间: 归一化 [-1,1]^4 -> [x位置, 入射角, 喷距, 喷量dwell]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        # 观测: 当前剖面(obs_points) + 目标剖面(obs_points) + 剩余步数比例(1)
        obs_dim = 2 * self.obs_points + 1
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(obs_dim,), dtype=np.float32
        )

        self._step_count = 0
        self._prev_mse = None

    # ------------------------------------------------------------------ #
    def _build_sim(self):
        p = read_parameters.parameters(self.parameter_file)
        # 扩大基体域, 给大目标留出喷斑余量, 避免喷斑溢出域边界产生堆积假象
        p.bound[0] = -self.domain_x
        p.bound[1] = self.domain_x
        if self.nozzle_r_override is not None:
            p.nozzle_r = self.nozzle_r_override  # 更细的喷斑 -> 边缘更锐
        # 用一个占位轨迹构造 sim; 轨迹本身不会被用到 (我们手动驱动每一步)
        ang = np.deg2rad(30.0)
        p.repeat_parameter = np.array([1, 30 * np.sin(ang), 30 * np.cos(ang), -ang])
        self.parameter = p
        self.geometry = creat_geometry.substrat_geometry(p)
        traj = get_nozzle_trajectory.nozzle_trajectory(p, self.geometry)
        self.sim = simulationCore_2d.simulation_2d(p, traj, self.geometry)

    def _deposit(self, pose: np.ndarray, j: int, dwell: float = 1.0) -> bool:
        """在给定喷嘴位姿喷一遍(乘以 dwell 倍率), 更新 sim.substrat_deko。返回是否成功。"""
        s = self.sim
        p = self.parameter
        try:
            ci, sa, na, dist, idx, npos = s.find_array_simple(pose)
            if ci.shape[0] < 2 or idx[1] <= idx[0]:
                return False
            pos_in_nozzle = s.rotaion_2(
                np.vstack((ci[:, 0] - pose[0], ci[:, 1] - pose[1])), pose[2]
            )
            xr = s._rescale_nozzle_x(pos_in_nozzle, s.nozz_r)
            md, _dx = s.mass_distribution_2(xr)
            angle = np.pi / 2 - np.abs(na - sa)
            contour = s.substrat_deko[idx[0]:idx[1], 1] - s.substrat[idx[0]:idx[1], 1]
            a1 = s.get_deposition_correction_array(contour)
            if j <= p.modell_critical_time:
                a1 = a1 * p.modell_multi_before_critical_time
            rescale = max(abs(float(getattr(p, "modell_a_1_rescale", 1.0) or 1.0)), 1e-9)
            a1 = a1 * np.tanh((j - p.modell_critical_time) / rescale)
            de = s.calculat_deposition_efficiency(angle, a1)
            mi = de * md * p.modell_a * float(dwell)
            mi = s.rotaion(np.vstack((np.zeros(mi.shape[0]), mi)), -pose[2])
            add = mi[1, :]
            if not np.all(np.isfinite(add)):
                return False
            s.substrat_deko[idx[0]:idx[1], 1] += add
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    def _current_profile_roi(self) -> np.ndarray:
        return (self.sim.substrat_deko[self.roi_mask, 1] - self.z_base[self.roi_mask])

    def _mse(self) -> float:
        prof = self._current_profile_roi()
        return float(np.mean((prof - self.target_roi) ** 2))

    def _get_obs(self) -> np.ndarray:
        prof = self._current_profile_roi()[self.samp_idx]
        t_frac = 1.0 - self._step_count / self.max_steps
        obs = np.concatenate([prof / self.H, self.target_obs / self.H, [t_frac]])
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # 重置涂层表面为原始基体 (快速, 无需重建整个对象)
        self.sim.substrat_deko = self.sim.substrat.copy()
        # 课程学习: 以一定概率从"半成品目标"开局, 教策略在任意残缺状态下补料(打散边缘局部最优)
        if self.curriculum_prob > 0.0 and self.np_random.random() < self.curriculum_prob:
            alpha = float(self.np_random.uniform(0.0, 0.8))  # 已填充比例
            self.sim.substrat_deko[self.roi_mask, 1] = (
                self.z_base[self.roi_mask] + alpha * self.target_roi
            )
        self._step_count = 0
        self._prev_mse = self._mse()
        return self._get_obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        x_pos = a[0] * self.x_range
        orient = a[1] * self.orient_range
        standoff = self.nozzle_y + a[2] * self.standoff_range
        # a[3] in [-1,1] -> dwell in [dwell_min, dwell_max]
        dwell = self.dwell_min + (a[3] + 1.0) * 0.5 * (self.dwell_max - self.dwell_min)
        pose = np.array([x_pos, standoff, orient], dtype=float)

        ok = self._deposit(pose, self._step_count, dwell)
        self._step_count += 1

        prof = self._current_profile_roi()
        err = prof - self.target_roi
        cur_mse = float(np.mean(err ** 2))
        cur_rmse = float(np.sqrt(cur_mse))
        # 稠密对称奖励: 每步直接惩罚"与目标的均方根偏差"(过冲/欠冲同等对待)。
        # 填到目标后最优动作是 dwell=0(停喷)保持, 继续堆积或喷不够都会被扣分。
        reward = -(cur_rmse / self.H)
        if not ok:
            reward -= 0.1  # 无效动作(喷到界外/退化)轻微惩罚
        self._prev_mse = cur_mse

        terminated = False
        truncated = self._step_count >= self.max_steps
        if truncated:
            # 终点奖励: 最终形状越贴合越高 (强化收敛)
            reward += (1.0 - cur_rmse / self.H) * 20.0

        info = {"mse": cur_mse, "rmse": cur_rmse}
        return self._get_obs(), float(reward), terminated, truncated, info

    # 供外部取最终剖面画图
    def get_profiles(self):
        return self.x_roi.copy(), self._current_profile_roi().copy(), self.target_roi.copy()

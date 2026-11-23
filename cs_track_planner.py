"""
二维轨道规划器(真实单位): 目标截面高度曲线 -> 每条轨道的位置、遍数、走速(mm/s)。

物理图景(和 AP1/AP2/AP3 实验一致):
  喷嘴垂直, 沿"垂直于截面"的方向走直线轨道; 截面内只做轨道之间的横移。
  所以截面形状由三样东西决定: 轨道放在哪(x_i)、每条轨道走几遍、每遍走多快。

所有物理量都由 cs_process.py 从项目文件读取(模型参数、送粉率、实验做过的走速/喷距/步距),
时间换算是 1 个仿真步 = 1 ms: 以走速 v 走一遍 = 在该轨道位置喷 喷嘴宽度 / v / 1 ms 步。

求解: 每条轨道的总剂量 D_i(仿真步数)要么是 0(不喷这条), 要么 >= 最快走一遍的剂量。
      先 NNLS, 再对"喷/不喷"做局部搜索, 每次用带下界的最小二乘重解。
      然后在仿真里执行, 用误差修正目标再解 refine 次(补偿涂层长高带来的非线性)。
      D_i -> 遍数 n_i = ceil(D_i / 最慢一遍的剂量), 走速 v_i = 喷嘴宽度 * n_i / (D_i * 1 ms)。

用法:
    from cs_track_planner import TrackPlanner
    planner = TrackPlanner(material="cu")
    plan = planner.plan(target)          # target: 在 planner.x 上的目标高度 (mm)
    plan["tracks"]                       # 每行: x(mm), 遍数, 走速(mm/s)

运行自带示例:  python shape_control/cs_track_planner.py
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT

import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import lsq_linear, nnls

import creat_geometry, simulationCore_2d
import cs_process

DOMAIN_X = 30.0        # 计算域半宽 mm(纯数值设置, 要比目标宽出足够余量)
ROWS_HALF = 24.0       # 误差评价范围 |x| <= ROWS_HALF


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


class Sim2D:
    """包一层主仿真 simulationCore_2d: 任意位姿逐步沉积, 公式和 simulation_start_simple 相同。"""

    def __init__(self, p):
        p.bound[0], p.bound[1] = -DOMAIN_X, DOMAIN_X
        g = creat_geometry.substrat_geometry(p)
        start = types.SimpleNamespace(trajectory=np.array([[0.0], [1.0], [0.0]]))   # 占位, 实际轨迹逐步给
        self.s, self.p = simulationCore_2d.simulation_2d(p, start, g), p
        self.base = self.s.substrat.copy()
        self.x = self.base[:, 0]
        self.rows = np.abs(self.x) <= ROWS_HALF
        self.x_rows = self.x[self.rows]
        self.reset()

    def reset(self):
        self.s.substrat_deko = self.base.copy()
        self.j = 0                                   # 已执行的仿真步数(起始阶段的修正要用)

    def height(self):
        return (self.s.substrat_deko[:, 1] - self.base[:, 1])[self.rows]

    def footprint(self, pose, j=None):
        """当前表面上, 该位姿沉积一步的增高。j = 步序号(None 表示稳态)。返回 (i0, i1, add) 或 None。"""
        s, p = self.s, self.p
        ci, sa, na, _dist, idx, _npos = s.find_array_simple(pose)
        if ci.shape[0] < 2 or idx[1] <= idx[0] or idx[0] <= 0 or idx[1] >= self.x.size:
            return None
        pin = s.rotaion_2(np.vstack((ci[:, 0] - pose[0], ci[:, 1] - pose[1])), pose[2])
        md, _ = s.mass_distribution_2(s._rescale_nozzle_x(pin, s.nozz_r))
        angle = np.pi / 2 - np.abs(na - sa)
        a1 = s.get_deposition_correction_array(s.substrat_deko[idx[0]:idx[1], 1] - self.base[idx[0]:idx[1], 1])
        if j is not None:
            if j <= p.modell_critical_time:
                a1 = a1 * p.modell_multi_before_critical_time
            a1 = a1 * np.tanh((j - p.modell_critical_time) / max(abs(float(p.modell_a_1_rescale)), 1e-9))
        de = s.calculat_deposition_efficiency(angle, a1)
        add = s.rotaion(np.vstack((np.zeros(md.shape[0]), de * md * p.modell_a)), -pose[2])[1, :]
        if not np.all(np.isfinite(add)):
            return None
        return int(idx[0]), int(idx[1]), add

    def step(self, pose):
        fp = self.footprint(pose, self.j)
        self.j += 1
        if fp is not None:
            self.s.substrat_deko[fp[0]:fp[1], 1] += fp[2]
        return fp

    def basis(self, poses):
        """在当前表面上建喷斑基: 每列 = 一个位姿稳态沉积一步的剖面(只算不加)。"""
        A = np.zeros((self.x_rows.size, len(poses)))
        full = np.zeros(self.x.size)
        for k, pose in enumerate(poses):
            fp = self.footprint(pose)
            if fp is not None:
                full[:] = 0.0
                full[fp[0]:fp[1]] = fp[2]
                A[:, k] = full[self.rows]
        return A


class TrackPlanner:
    def __init__(self, material="cu", feed_rpm=None, standoff=None, track_step=None, v_min=None, v_max=None,
                 margin=3.0, refine=2, smooth=0.0):
        """
        material  : "cu" 或 "fe"(316L), 决定用哪套辨识参数
        feed_rpm  : 送粉率 1/min; None = Parameter.ini 里的值
        standoff  : 喷距 mm; None = 实验里最常用的喷距
        track_step: 候选轨道间距 mm; None = 实验步距的中位数。实际用哪些轨道由求解决定
        v_min/max : 允许的走速 mm/s; None = 实验做过的最小/最大走速
        margin    : 候选轨道比目标两端多出的范围 mm
        refine    : 仿真修正次数
        smooth    : 相邻轨道剂量的平滑权重(0 = 不平滑)
        """
        exp = cs_process.experiments()
        self.material = material
        self.standoff = float(exp["standoff_most_used"] if standoff is None else standoff)
        self.track_step = float(np.median(exp["track_steps"]) if track_step is None else track_step)
        self.v_min = float(min(exp["speeds"]) if v_min is None else v_min)
        self.v_max = float(max(exp["speeds"]) if v_max is None else v_max)
        self.margin, self.refine, self.smooth = float(margin), int(refine), float(smooth)
        self.feed_rpm = feed_rpm
        self.sim = Sim2D(cs_process.params_2d(material, feed_rpm))
        self.x = self.sim.x_rows
        self.dose_min = cs_process.steps_per_pass(self.sim.p, self.v_max)    # 最快走一遍的剂量(步)
        self.dose_max = cs_process.steps_per_pass(self.sim.p, self.v_min)    # 最慢走一遍的剂量(步)
        col = self.sim.basis(self._poses(np.array([0.0])))[:, 0]
        self.step_peak = float(col.max())               # 一个仿真步的峰高 mm
        half = self.x[col > col.max() / 2]
        self.fwhm = float(half.max() - half.min())

    def _poses(self, xs):
        return np.column_stack((xs, np.full(xs.size, self.standoff), np.zeros(xs.size)))

    def _fit(self, A, t, active):
        D = np.zeros(A.shape[1])
        if self.smooth > 0:                      # 二阶差分惩罚, 没启用的轨道按剂量 0 参与
            P = np.diff(np.eye(A.shape[1]), 2, axis=0) * self.smooth * self.step_peak
            A, t = np.vstack((A, P)), np.concatenate((t, np.zeros(P.shape[0])))
        if active.any():
            D[active] = lsq_linear(A[:, active], t, bounds=(self.dose_min, np.inf)).x
        return D, float(np.sum((A @ D - t) ** 2))

    def _solve(self, A, t):
        """每条轨道 D = 0 或 D >= dose_min: NNLS 起步, 再逐条试"加上/去掉", 有改善就接受。"""
        w, _ = nnls(A, t)
        active = w >= 0.5 * self.dose_min
        D, sse = self._fit(A, t, active)
        while True:
            best = None
            for i in range(A.shape[1]):
                trial = active.copy(); trial[i] = not trial[i]
                D2, sse2 = self._fit(A, t, trial)
                if sse2 < sse * (1 - 1e-6) and (best is None or sse2 < best[2]):
                    best = (trial, D2, sse2)
            if best is None:
                return D
            active, D, sse = best

    def schedule(self, D):
        """总剂量 -> (遍数, 走速)。取最少遍数, 走速自然落在 [v_min, v_max] 内。"""
        n = np.where(D > 0, np.ceil(D / self.dose_max - 1e-9), 0).astype(int)
        v = np.where(n > 0, self.sim.p.nozzle_r * n / (np.maximum(D, 1e-12) * cs_process.STEP_TIME_S), 0.0)
        return n, v

    def passes(self, xs, D):
        """逐层来回喷: 每层把还有剩余遍数的轨道各走一遍。返回 [(层号, 轨道序号, 这一遍的仿真步数)]。"""
        n, _ = self.schedule(D)
        layers = int(n.max()) if n.size else 0
        out = []
        for k in range(layers):
            order = np.arange(xs.size) if k % 2 == 0 else np.arange(xs.size)[::-1]
            for i in order:
                if n[i] == 0 or (k + 1) * n[i] // layers == k * n[i] // layers:
                    continue                                  # 这条轨道这一层不喷
                m = k * n[i] // layers                        # 这是该轨道的第 m 遍
                out.append((k, int(i), int(round((m + 1) * D[i] / n[i])) - int(round(m * D[i] / n[i]))))
        return out

    def trajectory(self, xs, D):
        """把 passes() 展开成仿真轨迹 (N,3): 一遍 = 在该轨道位置连喷若干步。"""
        traj = []
        for _, i, steps in self.passes(xs, D):
            traj += [(xs[i], self.standoff, 0.0)] * steps
        return np.array(traj).reshape(-1, 3)

    def simulate(self, traj):
        self.sim.reset()
        for pose in traj:
            self.sim.step(pose)
        return self.sim.height()

    def plan(self, target):
        target = np.asarray(target, dtype=float)
        inside = self.x[target > 0.02 * target.max()]
        mid, half = 0.5 * (inside.min() + inside.max()), 0.5 * (inside.max() - inside.min()) + self.margin
        k = int(np.floor(half / self.track_step))
        xs = mid + self.track_step * np.arange(-k, k + 1)     # 关于目标中心对称的候选轨道
        self.sim.reset()
        A = self.sim.basis(self._poses(xs))

        best, t_eff = None, target.copy()
        for _ in range(self.refine + 1):
            D = self._solve(A, t_eff)
            traj = self.trajectory(xs, D)
            h = self.simulate(traj)
            if best is None or rmse(h, target) < best["rmse"]:
                best = dict(xs=xs, D=D, traj=traj, predicted=h, rmse=rmse(h, target))
            t_eff = np.clip(t_eff + (target - h), 0.0, None)
        n, v = self.schedule(best["D"])
        used = n > 0
        best["tracks"] = np.column_stack((xs[used], n[used], v[used]))
        return best

    def verify_in_main_sim(self, traj):
        """把轨迹交给未改动的主仿真 simulation_start_simple 跑一遍(同一套参数)。"""
        p = cs_process.params_2d(self.material, self.feed_rpm)
        p.bound[0], p.bound[1] = -DOMAIN_X, DOMAIN_X
        g = creat_geometry.substrat_geometry(p)
        s = simulationCore_2d.simulation_2d(p, types.SimpleNamespace(trajectory=np.asarray(traj).T.copy()), g)
        s.substrat_deko = s.substrat.copy()
        s.simulation_start_simple()
        return (s.substrat_deko[:, 1] - s.substrat[:, 1])[self.sim.rows]


def demo_targets(x):
    return {
        "ellipse_20x5": 5.0 * np.sqrt(np.clip(1 - (x / 10) ** 2, 0, 1)),
        "two_bumps": 3.0 * np.exp(-((x + 5) / 3.0) ** 2) + 1.5 * np.exp(-((x - 5) / 2.5) ** 2),
        "ramp_plateau": np.interp(x, [-10, -2, 6, 9], [0, 2.0, 2.0, 0], left=0, right=0),
        "box_16x0.5": np.where(np.abs(x) <= 8, 0.5, 0.0),
    }


if __name__ == "__main__":
    simulationCore_2d.ic.disable()
    planner = TrackPlanner()
    x = planner.x
    print(f"材料 {planner.material}, 送粉率 {planner.sim.p.rpm_n * 60:g}/min, 喷距 {planner.standoff:g} mm, "
          f"走速 {planner.v_min:g}-{planner.v_max:g} mm/s, 候选轨道间距 {planner.track_step:g} mm")
    print(f"单道半高宽 {planner.fwhm:.2f} mm; 一遍的峰高: {planner.v_min:g} mm/s ({planner.dose_max:g} 步) -> "
          f"{planner.step_peak * planner.dose_max:.3f} mm, {planner.v_max:g} mm/s ({planner.dose_min:g} 步) -> "
          f"{planner.step_peak * planner.dose_min:.3f} mm\n")
    tg = demo_targets(x)
    fig, axes = plt.subplots(len(tg), 2, figsize=(13, 2.8 * len(tg)), squeeze=False)
    print(f"{'target':<14}{'tracks':>7}{'passes':>8}{'main-sim rmse':>15}{'max err':>9}{'planner vs main':>17}"
          f"{'speed used mm/s':>18}")
    for r, (name, target) in enumerate(tg.items()):
        plan = planner.plan(target)
        real = planner.verify_in_main_sim(plan["traj"])
        tr = plan["tracks"]
        np.save(_os.path.join(OUT, f"track_{name}.npy"), plan["traj"])
        np.savetxt(_os.path.join(OUT, f"track_{name}.csv"), tr, delimiter=",", fmt=["%.2f", "%d", "%.1f"],
                   header="x_mm,passes,speed_mm_s", comments="")
        print(f"{name:<14}{len(tr):>7}{int(tr[:, 1].sum()):>8}{rmse(real, target):>15.4f}"
              f"{np.abs(real - target).max():>9.3f}{rmse(plan['predicted'], real):>17.6f}"
              f"{tr[:, 2].min():>12.0f}-{tr[:, 2].max():.0f}", flush=True)
        axl, axr = axes[r]
        axl.plot(x, target, "k--", lw=1.2, label="target")
        axl.plot(x, real, "tab:red", lw=1.3, label="main sim, planned tracks")
        axl.set_title(f"{name}  ({len(tr)} tracks, {int(tr[:, 1].sum())} passes)")
        axl.set_ylabel("height / mm"); axl.legend(fontsize=8); axl.grid(alpha=0.3)
        axr.bar(tr[:, 0], tr[:, 1], width=0.6 * planner.track_step, color="tab:blue", alpha=0.75)
        axr.set_ylabel("passes", color="tab:blue"); axr.set_title("plan per track"); axr.grid(alpha=0.3)
        ax2 = axr.twinx()
        ax2.plot(tr[:, 0], tr[:, 2], "o", color="tab:orange", ms=4)
        ax2.set_ylim(planner.v_min * 0.9, planner.v_max * 1.1); ax2.set_ylabel("speed / (mm/s)", color="tab:orange")
        axr.set_xlim(axl.get_xlim())
    axes[-1, 0].set_xlabel("x / mm"); axes[-1, 1].set_xlabel("track position x / mm")
    fig.tight_layout()
    out = _os.path.join(OUT, "track_planner_demo.png")
    fig.savefig(out, dpi=130)
    print(f"\n[done] 图 -> {out}\n       每条轨道的方案 -> {OUT}/track_<target>.csv,  仿真轨迹 -> track_<target>.npy")

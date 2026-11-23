# 留档(2026-11-19): 整理代码前的完整版 cs_plan3d.py, 含全部旧模式(routes / path / passes / gated)和当时的运动规划。
# 不再维护。要运行: 复制回 shape_control/ 目录(它从那里导入 _paths、cs_process 和上级目录的仿真代码)。
"""
三维直接规划器: 目标高度图 T(x, y) -> 喷嘴路线(默认由形状自动生成)和沿途的走速、喷嘴高度和方向。

设定(全部由 cs_process.py 读取或给出, 见那里的来源说明):
  模型      Parameter_3d.ini 的喷斑参数, 公式照搬 simulationCore_3d.simulation_start_3d
            (圆形喷斑, 半径随喷距发散, 截断高斯分布, 增高再乘入射角余弦)。
  基板/喷距 Parameter_3d.ini 的 geometry_3d(基板) 和 mastercam_surface_offset_mm(喷距), 喷嘴垂直、高度不变。
  时间      1 个轨迹点 = 1 ms, 所以相邻两点的间距 = 走速 * 1 ms。
  工艺窗口  走速范围、轨道间距取自实验记录; 机械臂加速度上限是使用者给定的。

喷枪全程出粉: 加减速、掉头、换轨道时都在出粉, 喷嘴经过基板上的任何地方都会留下涂层。喷嘴随涂层抬高, 始终保持喷距
(Planner3D(follow=True), 默认), 所以模型一直用在它校准过的喷距上, 目标也可以高过喷距。

mode="auto"(默认): 运动规划, 一次求出整条喷嘴轨迹, 见 _plan_motion。轨迹是时间上的三次 B 样条, 控制点的位置和
  时间尺度一起优化(路径形状和走速同时定), 约束是喷嘴端点的真实加速度(含喷嘴抬高、转喷头) <= 使用者给定的上限,
  目标是仿真高度和目标高度的均方误差。初始猜测是一条横跨形状短方向的平行笔画路线; 之后 MOTION_ROUNDS 轮
  "优化 -> 仿真 -> 用仿真结果更新模型"。任意形状、任意朝向都适用, 不在几种走法之间挑。

mode="routes"(对比用): 旧的做法, 几种由形状生成的路线都算一遍、用仿真挑最好的, 见 _best_route:
  从目标轮廓生成三种走法: 轮廓逐层往里缩(间距 track_step)的一圈圈; 沿目标主轴(最小外接矩形的长边)的平行笔画;
  垂直于主轴的平行笔画(笔画只在轮廓里, 被洞切开就分成几笔)。每种都串成一条连续路线: 顺着切线从基板边直线进出,
  段和段之间的连接线在目标内部走最短路、不跨空白处; 平行笔画的先后和方向用贪心 + 2-opt/or-opt 排, 让连接最短、拐弯最少。
  弯道按曲率限速, 走速用和 "path" 相同的优化求解。每种先做 AUTO_SCREEN 轮"求解 -> 仿真 -> 修正", 误差最小的那种
  做完全部修正(误差记在 plan["candidates"] / plan["screened"])。喷嘴竖直和喷头跟随法向也各做一遍, 取好的。
  注意: 它只在 1 mm 一个的路线节点上检查加速度(切向 + 按节点算的曲率), 实际轨迹在掉头处会超过上限(见 README)。

mode="path": 一条连续路径, 走速在 0 到机械臂上限之间(使用者给定 1500 mm/s, 没有下限)
  从基板边缘沿第一条轨道进来, 在目标范围内逐条轨道来回走(每一笔两头都停下, 再移到下一笔的起点),
  最后沿最后一条轨道走到基板边缘出去。进出、掉头、换轨道的沉积全部计入。
  未知量是每一笔的起止位置和沿途的走速; 约束是加速度不超过 a_max、走速不超过 v_top。见 _plan_path。
  换轨道的方式见 Planner3D 的 turn: 默认在目标边上停下再换; turn="loop" 在目标外转半圆弯。
  注意: 这样规划出来的走速远低于实验范围, 单遍涂层也厚得多, 沉积模型在这个范围没有实验验证。

mode="passes": 每一遍都从基板一端匀滑地走到另一端, 走速在实验范围 [v_min, v_max] 内, 加减速和掉头放在基板外
  (和项目自带的三维轨迹 get_nozzle_trajectory.s_curve_multi_bo_3d 一样; 主仿真同样忽略基板外的轨迹点)。
  未知量是每条轨道的遍数和这条轨道每一遍共用的走速曲线, 见 _passes。
  后果: 一条轨道上最厚和最薄处最多差 v_max / v_min 倍, 走速变化又慢, 所以只有沿 x 贯穿基板的形状能做准。

mode="gated": 假设一笔之外可以停粉(只用来对比, 和设备条件不符)
  每段的总停留时间自由求解(_dose), 再拆成若干层, 每层里连续的若干段是一笔(_layers)。
  笔画之外的助跑和刹车假设不出粉, 只算出需要的距离。

三种走法都: 生成 1 ms 一个点的轨迹, 用快速前向模型逐点执行, 再用误差修正目标重解 refine 次。

运行自带示例:  python shape_control/cs_plan3d.py            # 规划示例目标并出图;  --mode passes / gated 换走法
               python shape_control/cs_plan3d.py --core     # 另外用三维主仿真核对一小段轨迹(较慢)
规划自己的形状: python shape_control/cs_plan3d.py --stl ../stl_file/my_part.stl
               STL 单位 mm, z 朝上; 目标高度 = STL 顶面到 STL 最低点的距离(--base-z 可改), 见 target_from_stl。
               位置: STL 的 xy 已在基板范围内就保持原位, 否则放到基板中心; --at X Y 指定包围盒中心放哪。
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, START_DIR

import argparse
import time
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import splu

import creat_geometry
import cs_process
from cs_process import STEP_TIME_S


SPEED_SMOOTH = 100.0    # Planner3D 的 speed_smooth 默认值(数值设置)
PATH_SMOOTH = 0.01      # Planner3D 的 path_smooth 默认值(数值设置)
TURN_OUT = 15.0         # Planner3D 的 turn_out 默认值 mm(数值设置)
ALPHAS = (1.0, 0.5, 0.25, 0.1)   # 走速优化的线搜索步长
PATH_ROUGH = 1e-5       # 连续路径里节点走速二阶差分的惩罚权重(数值设置): 压掉对涂层没有影响的"一快一慢"锯齿


COS_SLOPE_MIN = float(np.cos(np.radians(80.0)))   # 沿法向的生长换成竖直增高时 1/cos(坡角) 的上限(坡角最多按 80° 算)
TILT_MAX = 45.0         # 喷头跟随表面法向时的最大倾斜角 deg(按角度辨识的实验只做到 45°)
TIP_SHARE_PATH = 0.8    # 喷嘴端点总加速度里, 路径(水平)用的份额; 喷嘴抬高和转喷头用 TIP_SHARE_EXTRA, 0.8^2 + 0.6^2 = 1
TIP_SHARE_EXTRA = 0.6
AUTO_FOOT = 0.10        # 自动路线: 目标高度超过最高处这个倍数的区域算作目标轮廓(数值设置)
AUTO_AN = 0.8           # 自动路线: 弯道上法向加速度 v^2/r 最多用到 a_max 的这个倍数
AUTO_AT = 0.6           # 自动路线: 弯道上切向加速度最多用到 a_max 的这个倍数(0.8^2 + 0.6^2 = 1, 合起来不超过 a_max)
AUTO_CURVED_R = 30.0    # 自动路线: 曲率半径小于这个值 mm 的地方算弯道
AUTO_SKIP = 3           # 自动路线: 每一圈少走最后这么多个点(约 mm), 提前斜着换到下一圈, 免得起点附近重复喷(数值设置)
AUTO_SMOOTH = 1.5       # 自动路线: 整条路线先按这个间距 mm 等距重采样再磨圆, 消掉接头处的急弯; 0 = 不磨(数值设置)
AUTO_SCREEN = 2         # 自动路线: 每种走法先做这么多轮修正再比较, 只有最好的那种做完全部修正(数值设置)
AUTO_SCREEN_TIE = 0.05  # 自动路线: 先做的几轮里误差和最好的相差不到这个比例的走法, 也做完全部修正(数值设置)
AUTO_CROSS = 10.0       # 自动路线: 进出的直线每经过目标 1 mm, 相当于多走这么多 mm(数值设置)
MOTION_DT = 0.01        # 轨迹优化: 轨迹是时间上的均匀三次 B 样条, 控制点间隔 s(数值设置)
MOTION_SUB = 4          # 轨迹优化: 每个控制点间隔里取几个点算沉积(数值设置)
MOTION_ROUNDS = 3       # 轨迹优化: "优化轨迹 -> 仿真 -> 更新模型" 做几轮
MOTION_MARGIN = 0.97    # 轨迹优化: 优化时喷嘴端点加速度按上限的这个倍数约束, 留一点余量
MOTION_DIR_TIE = 0.05     # 轨迹优化: 两个起点的线性模型误差相差不到这个比例时取横跨长轴的(由 6 个测试形状的结果定)
MOTION_ITERS = 3000      # 轨迹优化: 增广拉格朗日每一步里 L-BFGS-B 最多迭代几次(一般几百次就收敛)
MOTION_DIR_STEP = 5.0    # 轨迹优化: 初始路线的笔画方向在 0-180° 里每隔这么多度试一次, 取笔画段数(掉头次数)最少的
MOTION_LAM = 1e-6       # 轨迹优化: 加速度平方的权重, 只为数值稳定(很小, 数值设置)
AUTO_STARTS = 8         # 自动路线: 平行笔画排顺序时从几个不同的起点各排一遍(数值设置)
AUTO_TURN = 3.0         # 自动路线: 选连接点时, 每转 1 rad 的弯相当于多走这么多 mm(数值设置; 弯越急越要减速、越容易堆料)


def _densify(P, step, closed=False):
    """折线加密, 相邻两点间距不超过 step。closed=True 时首尾也连上, 返回的折线不重复首点。"""
    P = np.asarray(P, dtype=float)
    Q = np.vstack((P, P[:1])) if closed else P
    out = [Q[:1]]
    for a, b in zip(Q[:-1], Q[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    out = np.vstack(out)
    return out[:-1] if closed else out


def _resample_closed(P, step):
    """闭合折线按弧长等距重采样, 间距约 step。"""
    Q = np.vstack((P, P[:1]))
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    n = max(3, int(round(s[-1] / step)))
    t = np.arange(n) * s[-1] / n
    return np.column_stack((np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])))


def _smooth_closed(P, iters=3):
    """闭合折线磨圆尖角: 加密到 0.5 mm, 做几次 Chaikin 切角, 再按 1 mm 重采样。尖角大约变成半径 1 mm 的圆角。"""
    Q = _densify(P, 0.5, closed=True)
    for _ in range(iters):
        R = np.roll(Q, -1, axis=0)
        out = np.empty((2 * len(Q), 2))
        out[0::2], out[1::2] = 0.75 * Q + 0.25 * R, 0.25 * Q + 0.75 * R
        Q = out
    return _resample_closed(Q, 1.0)


def _smooth_open(P, spacing, iters=3):
    """开折线磨圆: 按 spacing 等距重采样, 做几次 Chaikin 切角(两端点不动), 再按 1 mm 重采样。转角大约变成半径 0.7*spacing 的圆角。"""
    def resample(Q, step):
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        t = np.linspace(0.0, s[-1], max(2, int(round(s[-1] / step)) + 1))
        return np.column_stack((np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])))
    Q = resample(np.asarray(P, dtype=float), spacing)
    for _ in range(iters):
        out = np.empty((2 * len(Q), 2))                              # 首点 + 每段两个切点 + 末点
        out[0], out[-1] = Q[0], Q[-1]
        out[1:-1:2], out[2:-1:2] = 0.75 * Q[:-1] + 0.25 * Q[1:], 0.25 * Q[:-1] + 0.75 * Q[1:]
        Q = out
    return resample(Q, 1.0)


def _radii(P):
    """折线各节点处的曲率半径 mm(相邻三点的外接圆), 两端为无穷大。"""
    a, b, c = P[1:-1] - P[:-2], P[2:] - P[1:-1], P[2:] - P[:-2]
    cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    r = np.hypot(*a.T) * np.hypot(*b.T) * np.hypot(*c.T) / np.maximum(2.0 * cross, 1e-12)
    return np.r_[np.inf, r, np.inf]


def _bspline_basis(u):
    """均匀三次 B 样条在一段里的 4 个基函数(u 在 0-1)。"""
    return np.stack([(1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6, (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6],
                    axis=-1)


def _bspline_dbasis(u):
    return np.stack([-(1 - u) ** 2 / 2, (3 * u ** 2 - 4 * u) / 2, (-3 * u ** 2 + 2 * u + 1) / 2, u ** 2 / 2], axis=-1)


def _bspline_matrix(n_ctrl, s):
    """均匀三次 B 样条: 参数 s 处(以控制点间隔为单位, 0 <= s <= n_ctrl - 3)的点 = 返回的稀疏矩阵 @ 控制点。"""
    spans = n_ctrl - 3
    j = np.clip(np.floor(s).astype(int), 0, spans - 1)
    B = _bspline_basis(np.clip(s - j, 0.0, 1.0))
    rows = np.repeat(np.arange(len(s)), 4)
    return sparse.csr_matrix((B.ravel(), (rows, (j[:, None] + np.arange(4)).ravel())), shape=(len(s), n_ctrl))


class _GridDeposit:
    """
    平基板上的线性沉积模型(求解网格上): 轨迹上各点的停留时间按三次 B 样条权重摊到网格点上, 再和喷斑核卷积(FFT)。
    高度对轨迹点位置可导(B 样条权重光滑), 梯度是解析的。
    """

    def __init__(self, sim, cx, cy):
        self.x0, self.y0, self.g = float(cx[0]), float(cy[0]), float(cx[1] - cx[0])
        self.nx, self.ny = cx.size, cy.size
        m = int(np.ceil(sim.R0 / self.g)) + 1
        d = np.arange(-m, m + 1) * self.g
        G = sim.flat(d[None, :] ** 2 + d[:, None] ** 2) / STEP_TIME_S          # 喷嘴停在一点时每秒的增高 mm/s
        from scipy import fft as sfft
        self.fft = sfft
        self.shape = (sfft.next_fast_len(self.ny + m + 1), sfft.next_fast_len(self.nx + m + 1))
        Gp = np.zeros(self.shape)
        Gp[np.ix_(np.arange(-m, m + 1) % self.shape[0], np.arange(-m, m + 1) % self.shape[1])] = G
        self.FG = sfft.rfft2(Gp)

    def conv(self, M):
        Mp = np.zeros(self.shape)
        Mp[:self.ny, :self.nx] = M
        return self.fft.irfft2(self.fft.rfft2(Mp) * self.FG, s=self.shape)[:self.ny, :self.nx]

    def stencil(self, P):
        """每个点摊到周围 4x4 个网格点: 网格序号、权重、权重对 x / y 的导数。"""
        u, v = (P[:, 0] - self.x0) / self.g, (P[:, 1] - self.y0) / self.g
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        bu, bv = _bspline_basis(u - iu), _bspline_basis(v - iv)
        dbu, dbv = _bspline_dbasis(u - iu), _bspline_dbasis(v - iv)
        cols, rows = iu[:, None] + np.arange(-1, 3), iv[:, None] + np.arange(-1, 3)
        ok = ((cols >= 0) & (cols < self.nx))[:, None, :] & ((rows >= 0) & (rows < self.ny))[:, :, None]
        n = len(P)
        idx = np.where(ok, rows[:, :, None] * self.nx + cols[:, None, :], 0).reshape(n, 16)
        w = np.where(ok, bv[:, :, None] * bu[:, None, :], 0.0).reshape(n, 16)
        wx = np.where(ok, bv[:, :, None] * dbu[:, None, :], 0.0).reshape(n, 16) / self.g
        wy = np.where(ok, dbv[:, :, None] * bu[:, None, :], 0.0).reshape(n, 16) / self.g
        return idx, w, wx, wy

    def height(self, P, dwell):
        """轨迹点 P 各停留 dwell 秒后的高度。"""
        idx, w, _, _ = self.stencil(P)
        return self.conv(np.bincount(idx.ravel(), (w * dwell).ravel(), minlength=self.ny * self.nx).reshape(self.ny, self.nx))


def rmse(a, b):
    return float(np.sqrt(np.nanmean((np.asarray(a) - np.asarray(b)) ** 2)))


def summit(T):
    """目标最高处的 (行, 列); 最高处是一片平台时取平台中间。"""
    top = T >= 0.999 * T.max()
    rows, cols = np.flatnonzero(top.any(axis=1)), np.flatnonzero(top.any(axis=0))
    return int(rows[rows.size // 2]), int(cols[cols.size // 2])


def _qp(P, q, A, lo, hi, x, iters=800, rho=0.1, sigma=1e-6, alpha=1.6, eps=1e-3):
    """
    二次规划 min 1/2 x'Px + q'x, lo <= Ax <= hi, 用 ADMM 解(OSQP 的迭代格式, rho 自动调整)。x 是初值。
    只要中等精度: 调用它的地方之后都会把约束严格落实。
    """
    n = P.shape[0]
    eye, At = sparse.identity(n, format="csc"), A.T.tocsc()
    AtA = (At @ A).tocsc()
    factor = lambda r: splu((P + sigma * eye + r * AtA).tocsc()).solve
    solve, refactored = factor(rho), 0
    z, y = np.clip(A @ x, lo, hi), np.zeros(A.shape[0])
    for it in range(iters):
        xt = solve(sigma * x - q + At @ (rho * z - y))
        zt = alpha * (A @ xt) + (1.0 - alpha) * z
        x = alpha * xt + (1.0 - alpha) * x
        z_new = np.clip(zt + y / rho, lo, hi)
        y = y + rho * (zt - z_new)
        z = z_new
        if it % 25 == 24:
            Ax, Px, Aty = A @ x, P @ x, At @ y
            rp, rd = np.abs(Ax - z).max(), np.abs(Px + q + Aty).max()
            sp = max(np.abs(Ax).max(), np.abs(z).max(), 1e-12)
            sd = max(np.abs(Px).max(), np.abs(Aty).max(), np.abs(q).max(), 1e-12)
            if rp <= eps * (1.0 + sp) and rd <= eps * (1.0 + sd):
                break
            scale = np.sqrt((rp / sp) / max(rd / sd, 1e-12))
            if (scale > 5.0 or scale < 0.2) and refactored < 8:
                rho = float(np.clip(rho * scale, 1e-6, 1e6))
                solve, refactored = factor(rho), refactored + 1
    return x


class Sim3D:
    """simulation_start_3d 的沉积公式的快速实现: 垂直喷嘴, 高度图, 每调用一次 step = 一个轨迹点。"""

    def __init__(self, p, x_axis, y_axis, follow=False, angle_table=None, tilt_max=0.0):
        """
        follow     : 喷嘴随涂层抬高, 喷嘴到正下方涂层(喷斑中心 R0/2 以内的平均高度)的距离保持喷距不变。
        angle_table: (入射角 deg, 沉积比例), 见 cs_process.angle_efficiency。给了就按涂层表面的倾角(喷嘴竖直, 倾角就是
                     喷流打在表面上的入射角)给沉积打折; None = 照搬 simulationCore_3d, 只乘入射角的余弦。
        tilt_max   : > 0 时喷头跟随喷斑中心一带的平均表面法向(倾斜角不超过它, deg); 0 = 喷嘴竖直。
                     也可以在 run(axis=...) 里直接给定每个点的喷流方向。
        """
        self.follow = bool(follow)
        self.angle_table = angle_table
        self.tilt_max = float(tilt_max)
        self.axis = np.zeros((0, 3))
        self.rise = np.zeros(0)
        self.x, self.y = np.asarray(x_axis, dtype=float), np.asarray(y_axis, dtype=float)
        self.grid = float(self.x[1] - self.x[0])
        self.standoff = float(p.mastercam_surface_offset_mm)
        self.r0, self.tan, self.k2 = float(p.nozzle_r), float(np.tan(p.displacement_angle)), float(p.modell_k_2)
        self.s0 = float(p.modell_a * p.rpm_n * p.volumen)            # 喷斑中心每步增高 mm
        self.e = float(np.exp(-self.k2))
        self.R0 = float(np.sqrt(self.r0 ** 2 + (self.standoff * self.tan) ** 2))   # 平基板上的喷斑半径
        self.m = int(np.ceil(self.R0 / np.cos(np.radians(max(self.tilt_max, 0.0))) / self.grid)) + 1   # 倾斜时喷斑会拉长
        self.h = np.zeros((self.y.size, self.x.size))

    def reset(self):
        self.h[:] = 0.0

    def flat(self, r2):
        """平基板上距喷斑中心 r 处每步的增高。"""
        g = (np.exp(-self.k2 * r2 / self.R0 ** 2) - self.e) / (1.0 - self.e)
        return np.where(r2 < self.R0 ** 2, self.s0 * g * self.standoff / np.sqrt(r2 + self.standoff ** 2), 0.0)

    def step(self, cx, cy, rise=None, axis=None):
        """
        一个轨迹点。(cx, cy) 是喷流轴线打到表面的点。rise = 喷斑中心表面比基板高多少 mm(喷嘴跟着抬高);
        None 时 follow 模式自己算, 否则为 0。axis = 喷流方向(单位向量, 朝下); None 时竖直, 或 tilt_max > 0 时对准表面法向。
        返回用到的 (rise, axis)。
        """
        vertical = np.array([0.0, 0.0, -1.0])
        ix, iy = int(round((cx - self.x[0]) / self.grid)), int(round((cy - self.y[0]) / self.grid))
        i0, i1 = max(ix - self.m, 0), min(ix + self.m + 1, self.x.size)
        j0, j1 = max(iy - self.m, 0), min(iy + self.m + 1, self.y.size)
        if i1 - i0 < 3 or j1 - j0 < 3:
            return (0.0 if rise is None else float(rise)), (vertical if axis is None else np.asarray(axis, dtype=float))
        hw = self.h[j0:j1, i0:i1]
        dx, dy = (self.x[i0:i1] - cx)[None, :], (self.y[j0:j1] - cy)[:, None]
        r2 = dx * dx + dy * dy
        core = r2 <= (0.5 * self.R0) ** 2
        if rise is None:
            rise = float(hw[core].mean()) if self.follow and core.any() else 0.0
        if axis is None and self.tilt_max > 0 and core.any():          # 对准喷斑中心一带的平均表面法向
            gy, gx = np.gradient(hw, self.grid)
            n = np.array([-gx[core].mean(), -gy[core].mean(), 1.0])
            n /= np.linalg.norm(n)
            if n[2] < np.cos(np.radians(self.tilt_max)):
                s = np.sin(np.radians(self.tilt_max)) / max(np.hypot(n[0], n[1]), 1e-12)
                n = np.array([n[0] * s, n[1] * s, np.cos(np.radians(self.tilt_max))])
            axis = -n
        axis = vertical if axis is None else np.asarray(axis, dtype=float)
        if self.angle_table is not None or axis[2] > -1.0 + 1e-9:     # 通用公式; 下面的竖直写法只在和主仿真核对时用
            return rise, self._tilted(hw, dx, dy, rise, axis)
        dist = self.standoff + rise - hw                             # 喷嘴到当前表面的垂直距离
        inside = r2 < self.r0 ** 2 + (dist * self.tan) ** 2
        if not inside.any():
            return rise, axis
        g = (np.exp(-self.k2 * r2 / r2[inside].max()) - self.e) / (1.0 - self.e)
        gy, gx = np.gradient(hw, self.grid)
        if self.angle_table is None:                                 # 主仿真的写法: 乘射线和表面法向夹角的余弦, 再沿法向生长
            nrm = np.sqrt(gx * gx + gy * gy + 1.0)
            cos = np.abs(gx * dx + gy * dy + dist) / (nrm * np.sqrt(r2 + dist * dist)) * np.minimum(nrm, 1.0 / COS_SLOPE_MIN)
        else:                                                        # 平面上和上面一样; 斜面上按辨识出的入射角比例打折
            slope = np.degrees(np.arctan(np.hypot(gx, gy)))
            cos = dist / np.sqrt(r2 + dist * dist) * np.interp(slope, self.angle_table[0], self.angle_table[1])
        hw += np.where(inside, self.s0 * g * cos, 0.0)
        return rise, axis

    def _tilted(self, hw, dx, dy, rise, a):
        """
        倾斜喷嘴(喷流方向 a)的一步。喷嘴在喷斑中心 (0, 0, rise) 沿 -a 方向一个喷距处; 喷流是圆锥, 喷流截面上的分布和
        竖直时相同(按到轴线的距离)。竖直方向的增高 = 中心增高 * 分布 * cos(射线和轴线) * cos(入射角) / cos(表面倾角)
        * 入射角比例: 喷流截面单位面积的通量落到斜面上, 再换成竖直方向的厚度。
        没有角度表时(和主仿真核对用)照搬 simulationCore_3d: 分布按喷斑里最远的点归一化, 只乘射线和表面法向夹角的余弦。
        """
        vx, vy = dx + self.standoff * a[0], dy + self.standoff * a[1]
        vz = hw - (rise - self.standoff * a[2])
        za = vx * a[0] + vy * a[1] + vz * a[2]                       # 沿轴线的距离
        rho2 = vx * vx + vy * vy + vz * vz - za * za                 # 到轴线距离的平方
        R2 = self.r0 ** 2 + (za * self.tan) ** 2                     # 喷流在这个轴向距离上的截面半径的平方
        inside = (za > 0) & (rho2 < R2)
        if not inside.any():
            return a
        gy, gx = np.gradient(hw, self.grid)
        nrm = np.sqrt(gx * gx + gy * gy + 1.0)                       # 1 / cos(坡角): 沿法向的生长换成竖直方向的增高
        grow = np.minimum(nrm, 1.0 / COS_SLOPE_MIN)
        vlen = np.sqrt(vx * vx + vy * vy + vz * vz)
        if self.angle_table is None:                                 # 主仿真的写法
            g = (np.exp(-self.k2 * rho2 / rho2[inside].max()) - self.e) / (1.0 - self.e)
            fac = np.abs(-gx * vx - gy * vy + vz) / (nrm * vlen) * grow
        else:
            g = (np.exp(-self.k2 * rho2 / R2) - self.e) / (1.0 - self.e)  # 分布随锥一起放大
            cos_inc = np.abs(-gx * a[0] - gy * a[1] + a[2]) / nrm
            fac = za / vlen * cos_inc * grow * np.interp(np.degrees(np.arccos(np.clip(cos_inc, 0.0, 1.0))),
                                                       self.angle_table[0], self.angle_table[1])
        hw += np.where(inside, self.s0 * g * fac, 0.0)
        return a

    def run(self, xy, rise=None, axis=None):
        """逐点执行。rise / axis: 每个点的喷嘴抬高量和喷流方向(给定时照用); 实际用到的记在 self.rise / self.axis。"""
        out, ax = np.empty(len(xy)), np.empty((len(xy), 3))
        for n, (cx, cy) in enumerate(xy):
            out[n], ax[n] = self.step(cx, cy, None if rise is None else rise[n], None if axis is None else axis[n])
        self.rise, self.axis = out, ax
        return self.h


class Planner3D:
    def __init__(self, feed_rpm=None, track_step=None, v_min=None, v_max=None,
                 seg=1.0, solve_grid=0.5, dose_smooth=0.1, speed_smooth=SPEED_SMOOTH, refine=3, margin=2.0, a_max=None,
                 mode="auto", v_slow=None, path_smooth=PATH_SMOOTH, v_top=None, turn="stop", turn_out=TURN_OUT,
                 follow=True, angle=True, tilt=None, raster_in_auto=False, backend="auto", batch=16):
        """
        mode        : "auto"(默认) = 喷枪全程出粉, 运动规划: 一次优化出整条喷嘴轨迹(见 _plan_motion)。
                      "routes" = 对比用: 几种由形状生成的连续路线(一圈圈 / 两个方向的平行笔画)都算, 取仿真误差小的(_best_route)。
                      "path" = 喷枪全程出粉, 一条连续路径: 从基板边缘进入, 在目标范围内逐条轨道沿 x 来回走,
                               在基板上掉头, 走速在 0 到 v_top 之间。见 _plan_path。
                      "passes" = 喷枪全程出粉, 每一遍都沿 x 横穿整块基板, 走速在 [v_min, v_max] 内, 掉头在基板外。
                      "gated"  = 假设一笔之外可以停粉, 方案是很多短笔画(只用来对比, 见文件头)。
        v_slow      : 只用于 "path": 巡航走速的下限 mm/s(靠近掉头处的加减速段除外)。None = 不设下限, 只喷一层。
                      设了下限时, 一层喷不够厚的地方会分成几层。
        path_smooth : 只用于 "path": 同一笔里相邻两段单遍厚度之差的平滑权重(数值设置), 避免沿途走速忽快忽慢
        v_top       : 只用于 "path": 机械臂的走速上限 mm/s; None = cs_process.ROBOT_SPEED_MAX_MM_S(使用者给定)
        turn        : 只用于 "path": 一笔走完怎么换到下一条轨道。
                      "stop"(默认) = 在目标边缘附近停下, 移到相邻轨道再起步。每次停下都会留下约 1 mm 高的一堆,
                                     规划器把笔画端点放在目标够厚、堆得下的地方, 所以目标的薄边做不出来。
                      "loop" = 笔画多走 turn_out mm 到目标外, 不停下, 走半圆弯换轨道; 轨道隔着走(第 1, k+1, 2, k+2, ...
                               条), 让弯的半径大一些。目标内更准, 但同一侧的几次转弯叠在一起, 目标外会留下 1-2 mm 高的涂层,
                               两到六成的材料喷在目标外。
        turn_out    : 只用于 turn="loop": 笔画比目标轮廓多走的长度 mm(数值设置)
        feed_rpm    : 送粉率 1/min; None = Parameter_3d.ini 里的值
        track_step  : 轨道间距 mm; None = path 用 cs_process.TRACK_STEP_MM(使用者定的 2 mm),
                      passes / gated 用实验步距的中位数
        v_min/v_max : 实验走速范围 mm/s; None = 实验做过的最小/最大走速。passes / gated 用它作走速约束;
                      path 不受它约束, 只用它统计有多少喷涂时间落在实验范围之外
        seg         : 沿轨道的分段长度 mm(走速曲线的分辨率, 数值设置)
        solve_grid  : 求解时评价误差的网格 mm(数值设置; 仿真用 Parameter_3d.ini 的网格)
        dose_smooth : 第 1 步里相邻小段停留时间的平滑权重
        speed_smooth: 第 2 步里同一层相邻小段走速的平滑权重(软约束, 数值设置)
        refine      : 仿真修正次数(按入射角打折后斜面上的偏差要多修几次才能补回来)
        margin      : 候选轨道/小段比目标外沿多出的范围 mm
        a_max       : 喷嘴沿轨道的加速度上限 m/s2(硬约束); None = cs_process.ROBOT_ACCEL_MAX_M_S2, np.inf = 不限制
        follow      : 喷嘴随涂层抬高, 始终保持喷距(默认)。False = 喷嘴高度固定在基板上方一个喷距处。
        angle       : 按入射角给沉积打折(默认), 比例来自各喷射角单独辨识的参数(cs_process.angle_efficiency, 用三维粉末材料)。
                      False = 和主仿真一样只乘余弦。
        raster_in_auto: "routes" 模式下也把 "path" 的沿 x 来回扫描当作候选
        backend     : 快速沉积模型用哪个实现。"torch" = cs_sim3d_torch.Sim3DTorch, 每 batch 个 1 ms 点一起算, 在 GPU 上快得多;
                      "numpy" = Sim3D 一步一步算; "auto"(默认) = 有 CUDA GPU 就用 torch。没有入射角效率表(angle=False)时只能用 numpy。
        batch       : torch 版一批算多少个 1 ms 轨迹点(默认 16, 同一批里的点用批开始时的高度算法向和抬高)
        tilt        : True = 喷头跟随表面法向(最大 TILT_MAX), 让喷流尽量垂直打在涂层上; False = 喷嘴竖直;
                      "auto" = 两种都规划, 取仿真误差小的。None(默认) = "auto" 模式下 True(跟随法向), "routes" 模式下 "auto",
                      其余模式 False。
        a_max 是喷嘴端点的总加速度上限。喷嘴随涂层抬高或转喷头时, 路径(水平方向)只用其中 TIP_SHARE_PATH,
        抬高和转喷头用 TIP_SHARE_EXTRA, 两者垂直叠加不超过 a_max。
        """
        exp = cs_process.experiments()
        self.feed_rpm = feed_rpm
        self.p = cs_process.params_3d(feed_rpm)
        if track_step is not None:
            self.track_step, self.track_step_source = float(track_step), "调用时指定"
        elif mode in ("path", "auto", "routes"):
            self.track_step, self.track_step_source = float(cs_process.TRACK_STEP_MM), "使用者定的"
        else:
            self.track_step, self.track_step_source = float(np.median(exp["track_steps"])), "实验步距的中位数"
        self.v_min = float(min(exp["speeds"]) if v_min is None else v_min)
        self.v_max = float(max(exp["speeds"]) if v_max is None else v_max)
        self.seg, self.solve_grid, self.margin = float(seg), float(solve_grid), float(margin)
        self.dose_smooth, self.speed_smooth, self.refine = float(dose_smooth), float(speed_smooth), int(refine)
        self.a_total = float(cs_process.ROBOT_ACCEL_MAX_M_S2 if a_max is None else a_max)               # 喷嘴端点, m/s2
        if mode not in ("auto", "routes", "path", "passes", "gated"):
            raise ValueError(f"未知的 mode: {mode}")
        self.mode, self.gated = mode, mode == "gated"
        if tilt is None:
            tilt = {"auto": True, "routes": "auto"}.get(mode, False)
        if tilt not in (True, False, "auto"):
            raise ValueError(f"未知的 tilt: {tilt}")
        self.tilt_mode = tilt
        self.raster_in_auto = bool(raster_in_auto)
        self.backend, self.batch = backend, int(batch)
        self.follow, self.tilt = bool(follow), tilt is True                    # self.tilt: 当前这次规划用不用转喷头
        moving = self.follow or tilt in (True, "auto")
        self.a_max = self.a_total * (TIP_SHARE_PATH if moving else 1.0)        # 路径(水平方向)可用的加速度
        self.a_extra = self.a_total * (TIP_SHARE_EXTRA if moving else 0.0)     # 喷嘴抬高和转喷头可用的加速度
        self.material = cs_process.powder_material_3d()
        self.angle_table = cs_process.angle_efficiency(self.material) if angle else None
        self.v_slow = None if v_slow is None else float(v_slow)
        self.path_smooth = float(path_smooth)
        self.v_top = float(cs_process.ROBOT_SPEED_MAX_MM_S if v_top is None else v_top)
        if turn not in ("loop", "stop"):
            raise ValueError(f"未知的 turn: {turn}")
        if turn == "loop" and mode == "path" and v_slow is not None:
            raise ValueError('turn="loop" 目前只支持喷一层, 不能和 v_slow 一起用')
        self.turn, self.turn_out = turn, float(turn_out)
        self.grid = float(self.p.bound[2])
        geo = creat_geometry.substrat_geometry(self.p)               # 基板: 范围和上表面高度都读自几何
        self.plate = (float(geo.x_mesh.min()), float(geo.x_mesh.max()), float(geo.y_mesh.min()), float(geo.y_mesh.max()))
        self.plate_z = float(np.max(geo.m_mesh))
        probe = Sim3D(self.p, np.arange(-8, 8 + self.grid / 2, self.grid), np.arange(-8, 8 + self.grid / 2, self.grid))
        self.standoff, self.R0, self.s0 = probe.standoff, probe.R0, probe.s0
        xx, yy = np.meshgrid(probe.x, probe.y)
        self.Q = float(probe.flat(xx ** 2 + yy ** 2).sum() * self.grid ** 2 / STEP_TIME_S)   # 平基板沉积体积流量 mm3/s
        self.t_lo, self.t_hi = self.seg / self.v_max, self.seg / self.v_min              # 每层每段停留时间的范围 s
        # 加速度限制写成: 相邻两段的 (v / v_max)^2 相差不超过 dp_max (匀加速走过一段 seg)
        self.dp_max = 2.0 * self.a_max * 1000.0 * self.seg / self.v_max ** 2

    # ---------------------------------------------------------------- 网格和基
    def _setup(self, target_fn):
        x0, x1, y0, y1 = self.plate
        gx, gy = np.arange(x0, x1 + 1e-9, self.solve_grid), np.arange(y0, y1 + 1e-9, self.solve_grid)
        T = target_fn(*np.meshgrid(gx, gy))
        if T.max() <= 0:
            raise ValueError("目标在基板范围内全为 0")
        if T.max() >= self.standoff and not self.follow:
            raise ValueError(f"目标最高 {T.max():.1f} mm, 而喷嘴固定在基板上方 {self.standoff:g} mm(喷距), 喷不出这么高的形状")
        on = T > 0.02 * T.max()
        bx, by = gx[on.any(axis=0)], gy[on.any(axis=1)]
        pad = self.R0 + self.margin + 1.0
        k = int(round(self.solve_grid / self.grid))                  # 求解网格 = 仿真网格每 k 个取一个
        snap = lambda v, o: o + np.round((v - o) / self.solve_grid) * self.solve_grid
        if self.gated:
            rx0, rx1 = max(x0, snap(bx.min() - pad, x0)), min(x1, snap(bx.max() + pad, x0))
        else:
            rx0, rx1 = x0, x1                                        # 每一遍都横穿整块基板
        ry0, ry1 = max(y0, snap(by.min() - pad, y0)), min(y1, snap(by.max() + pad, y0))
        band = (float(ry0), float(ry1))                              # 目标附近: 误差在这个范围里算(沿 x 是整块基板)
        if self.mode in ("auto", "routes"):                          # 轨迹可以从基板任意一边进出: 整块基板都仿真
            ry0, ry1 = y0, y1
        fx, fy = np.arange(rx0, rx1 + self.grid / 2, self.grid), np.arange(ry0, ry1 + self.grid / 2, self.grid)
        cx, cy = fx[::k], fy[::k]
        xm, ym = 0.5 * (bx.min() + bx.max()), 0.5 * (by.min() + by.max())
        nt = int(np.floor((0.5 * (by.max() - by.min()) + self.margin) / self.track_step))
        tracks = ym + self.track_step * np.arange(-nt, nt + 1)
        if self.gated:
            ns = int(np.ceil((0.5 * (bx.max() - bx.min()) + self.margin) / self.seg))
            edges = xm + self.seg * np.arange(-ns, ns + 1)
        else:
            ns = (x1 - x0) / self.seg
            if abs(ns - round(ns)) > 1e-9:
                raise ValueError(f"基板沿 x 的长度 {x1 - x0:g} mm 不是分段长度 {self.seg:g} mm 的整数倍")
            edges = x0 + self.seg * np.arange(int(round(ns)) + 1)
        return dict(fx=fx, fy=fy, cx=cx, cy=cy, k=k, tracks=tracks, edges=edges, band=band,
                    T=target_fn(*np.meshgrid(cx, cy)), T_fine=target_fn(*np.meshgrid(fx, fy)))

    @staticmethod
    def _err(S, h):
        """仿真高度和目标的均方根误差, 在目标附近算: 沿 y 是目标外扩一个喷斑半径加余量, 沿 x 是整块基板。"""
        rows = (S["cy"] >= S["band"][0] - 1e-9) & (S["cy"] <= S["band"][1] + 1e-9)
        return rmse(h[::S["k"], ::S["k"]][rows], S["T"][rows])

    def _basis(self, S, sim):
        """K: (求解网格点数, 轨道数*段数), 每列 = 喷嘴在该段内匀速停留 1 s 在平基板上留下的高度。"""
        cx, cy, tracks, edges = S["cx"], S["cy"], S["tracks"], S["edges"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        m = max(1, int(round(self.seg / 0.25)))
        sub = ((np.arange(m) + 0.5) / m - 0.5) * self.seg
        rows, cols, vals = [], [], []
        for j, yt in enumerate(tracks):
            jy = np.flatnonzero(np.abs(cy - yt) < self.R0)
            dy2 = ((cy[jy] - yt) ** 2)[:, None]
            for i, xc in enumerate(centers):
                ix = np.flatnonzero(np.abs(cx - xc) < self.R0 + self.seg)
                if jy.size == 0 or ix.size == 0:
                    continue
                acc = sum(sim.flat((cx[ix] - (xc + d))[None, :] ** 2 + dy2) for d in sub) / (m * STEP_TIME_S)
                nz = acc > 0
                rows.append((jy[:, None] * cx.size + ix[None, :])[nz])
                cols.append(np.full(int(nz.sum()), j * centers.size + i))
                vals.append(acc[nz])
        shape = (cy.size * cx.size, tracks.size * centers.size)
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape)

    def _dose(self, K, T, nt, ns):
        """第 1 步: 每段总停留时间 t >= 0, 带相邻段平滑。"""
        kappa = self.Q / (self.seg * self.track_step)                # 均匀铺满时, 每段停留 1 s 对应的层厚 mm
        idx = np.arange(nt * ns).reshape(nt, ns)

        def diff(a, b):
            n = a.size
            return sparse.csr_matrix((np.r_[-np.ones(n), np.ones(n)], (np.r_[np.arange(n), np.arange(n)], np.r_[a, b])),
                                     shape=(n, nt * ns))

        w = self.dose_smooth * kappa
        A = sparse.vstack([K, w * diff(idx[:, :-1].ravel(), idx[:, 1:].ravel()),
                           w * diff(idx[:-1, :].ravel(), idx[1:, :].ravel())]).tocsr()
        b = np.concatenate([T.ravel(), np.zeros(A.shape[0] - K.shape[0])])
        return lsq_linear(A, b, bounds=(0.0, np.inf), lsq_solver="lsmr", lsmr_tol=1e-8, max_iter=200).x.reshape(nt, ns)

    def _layers(self, t):
        """第 2 步(单条轨道): 总停留时间 t -> 各层停留时间 u[层, 段], 0 表示该层不喷这段。"""
        lo, hi = self.t_lo, self.t_hi
        tau = t / lo
        ratio = hi / lo
        n = np.where(tau >= 0.5, np.clip(np.round(tau / (0.5 * (1 + ratio))), np.ceil(tau / ratio - 1e-9),
                                         np.maximum(1, np.floor(tau + 1e-9))), 0).astype(int)
        if n.max() == 0:
            return np.zeros((0, t.size))
        active = np.arange(n.max())[:, None] < n[None, :]            # [层, 段]
        var = -np.ones(active.shape, dtype=int)
        var[active] = np.arange(active.sum())
        nv = int(active.sum())
        seg_on = np.flatnonzero(n > 0)
        A1 = np.zeros((seg_on.size, nv))
        for r, i in enumerate(seg_on):
            A1[r, var[:n[i], i]] = 1.0                               # 各层之和 = 总停留时间
        pair = active[:, :-1] & active[:, 1:]
        A2 = np.zeros((int(pair.sum()), nv))
        kk, ii = np.nonzero(pair)
        A2[np.arange(kk.size), var[kk, ii]] = -1.0
        A2[np.arange(kk.size), var[kk, ii + 1]] = 1.0                # 同层相邻段尽量一样快
        w = np.sqrt(self.speed_smooth)
        sol = lsq_linear(np.vstack((A1, w * A2)), np.concatenate((tau[seg_on], np.zeros(A2.shape[0]))),
                         bounds=(1.0, ratio)).x
        if np.isfinite(self.a_max) and A2.shape[0]:
            sol = self._limit_accel(sol, sparse.csr_matrix(A1), sparse.csr_matrix(A2), tau[seg_on], ratio)
            sol = self._clamp_accel(sol, active, var)
        u = np.zeros(active.shape)
        u[active] = sol * lo
        return u

    def _limit_accel(self, x, A1, D, b, ratio, outer=3, iters=400, rho=10.0, sigma=1e-6, alpha=1.6):
        """
        带加速度上限重解一条轨道的分层: min |A1 x - b|^2 + speed_smooth |D x|^2, 1 <= x <= ratio, 加速度 <= a_max。
        x = 停留时间 / 最短停留时间 = v_max / v; D 的每一行是同一层里相邻两段的差。

        加速度限制是 |(v2/v_max)^2 - (v1/v_max)^2| <= dp_max, 对 x 不是线性的。在当前解附近线性化成
        |x2 - x1| <= g (g 按两段里较快的那段取, 偏保守), 重复 outer 次。每次是一个带线性不等式的二次规划,
        用 ADMM(OSQP 的迭代格式)解。收敛不完全也没关系: 之后 _clamp_accel 会把限制严格落实。
        """
        nv = x.size
        P = 2.0 * (A1.T @ A1 + self.speed_smooth * (D.T @ D))
        q = -2.0 * (A1.T @ b)
        A = sparse.vstack([sparse.identity(nv), D]).tocsc()
        solve = splu((P + sigma * sparse.identity(nv) + rho * (A.T @ A)).tocsc()).solve
        first, second = D.multiply(D < 0).multiply(-1.0).tocsr(), D.multiply(D > 0).tocsr()    # 每一行取出相邻的两段
        x = np.clip(x, 1.0, ratio)
        z, y = A @ x, np.zeros(A.shape[0])
        for _ in range(outer):
            g = 0.5 * self.dp_max * np.minimum(first @ x, second @ x) ** 3
            low, high = np.r_[np.ones(nv), -g], np.r_[np.full(nv, ratio), g]
            for it in range(iters):
                xt = solve(sigma * x - q + A.T @ (rho * z - y))
                zt = alpha * (A @ xt) + (1.0 - alpha) * z
                x = alpha * xt + (1.0 - alpha) * x
                z_new = np.clip(zt + y / rho, low, high)
                y = y + rho * (zt - z_new)
                z = z_new
                if it % 25 == 24 and np.abs(A @ x - z).max() < 1e-5 and np.abs(P @ x + q + A.T @ y).max() < 1e-4:
                    break
            x = np.clip(x, 1.0, ratio)
        return x

    def _clamp_accel(self, x, active, var):
        """把加速度上限严格落实: 在每一笔里对 (v / v_max)^2 做一次前向、一次后向扫描, 超出的地方只减速、不加速。"""
        x = x.copy()
        for k in range(active.shape[0]):
            cols = np.flatnonzero(active[k])
            if cols.size < 2:
                continue
            idx = var[k, cols]
            p = 1.0 / x[idx] ** 2
            for run in np.split(np.arange(cols.size), np.flatnonzero(np.diff(cols) > 1) + 1):   # 一笔 = 连续的若干段
                p[run] = self._slow_to_limit(p[run])
            x[idx] = 1.0 / np.sqrt(p)
        return x

    def _slow_to_limit(self, p, dp=None):
        """
        p = 一段连续路径上各段的 (v / v_max)^2。前向、后向各扫一遍, 相邻两段相差超过 dp 的地方把快的那段减速。
        dp=None 用 dp_max; 传 2 a seg 时 p 就是 v^2 本身。
        """
        p = np.array(p, dtype=float)
        dp = np.broadcast_to(self.dp_max if dp is None else dp, (max(p.size - 1, 0),))   # 也可以每对相邻段各给一个
        for i in range(1, p.size):
            p[i] = min(p[i], p[i - 1] + dp[i - 1])
        for i in range(p.size - 2, -1, -1):
            p[i] = min(p[i], p[i + 1] + dp[i])
        return p

    def _passes(self, K, T, nt, ns, state=None):
        """
        全程出粉时的求解: 轨道 j 走 n[j] 遍, 每一遍都横穿基板、用同一条走速曲线 x[j, :] (x = v_max / v)。
        同一条轨道上的剂量怎么在各遍之间分都不改变涂层, 所以让各遍相同。

        未知量: d[j, i] = 轨道 j 第 i 段的总停留时间(以"最快走一遍"为单位), s[j] = 遍数。
          s <= d <= ratio * s              每一遍的走速都在 [v_min, v_max] 内
          |d[i+1] - d[i]| <= s * g         每一遍的加速度不超过 a_max (在当前解附近线性化, 同 _limit_accel)
        先把 s 当连续量解, 四舍五入成整数遍数, 再固定遍数重解走速曲线, 最后把加速度上限严格落实。
        state 保存矩阵和上一次的解, 仿真修正时接着用。
        """
        ratio, nd, m = self.t_hi / self.t_lo, nt * ns, nt * (ns - 1)
        if state is None:
            idx = np.arange(nd).reshape(nt, ns)

            def diff(a, b):
                r = np.arange(a.size)
                return sparse.csr_matrix((np.r_[-np.ones(a.size), np.ones(a.size)], (np.r_[r, r], np.r_[a, b])), shape=(a.size, nd))

            Kt = (K * self.t_lo).tocsc()                             # 停留"最快走一遍"那么久留下的高度
            w = self.dose_smooth * self.Q / (self.seg * self.track_step) * self.t_lo
            Ds = sparse.vstack([diff(idx[:, :-1].ravel(), idx[:, 1:].ravel()), diff(idx[:-1, :].ravel(), idx[1:, :].ravel())])
            state = dict(Kt=Kt, Dx=diff(idx[:, :-1].ravel(), idx[:, 1:].ravel()),
                         P=sparse.block_diag([2.0 * (Kt.T @ Kt + w * w * (Ds.T @ Ds)), sparse.csr_matrix((nt, nt))]).tocsc(),
                         E=sparse.csr_matrix((np.ones(nd), (np.arange(nd), np.repeat(np.arange(nt), ns))), shape=(nd, nt)),
                         Ep=sparse.csr_matrix((np.ones(m), (np.arange(m), np.repeat(np.arange(nt), ns - 1))), shape=(m, nt)),
                         z=np.zeros(nd + nt), x=np.full((nt, ns), 0.5 * (1.0 + ratio)), first=True)
        st, inf, eye = state, np.inf, sparse.identity(nd)
        q = np.r_[-2.0 * (st["Kt"].T @ T.ravel()), np.zeros(nt)]

        def solve(s_lo, s_hi, z0):
            rows = [sparse.hstack([eye, -st["E"]]), sparse.hstack([eye, -ratio * st["E"]]),
                    sparse.hstack([sparse.csr_matrix((nt, nd)), sparse.identity(nt)])]
            lo, hi = [np.zeros(nd), np.full(nd, -inf), s_lo], [np.full(nd, inf), np.zeros(nd), s_hi]
            if np.isfinite(self.dp_max):
                g = sparse.diags(0.5 * self.dp_max * np.minimum(st["x"][:, :-1], st["x"][:, 1:]).ravel() ** 3) @ st["Ep"]
                rows += [sparse.hstack([st["Dx"], -g]), sparse.hstack([st["Dx"], g])]
                lo += [np.full(m, -inf), np.zeros(m)]
                hi += [np.zeros(m), np.full(m, inf)]
            return _qp(st["P"], q, sparse.vstack(rows).tocsc(), np.concatenate(lo), np.concatenate(hi), z0)

        z = st["z"]
        for _ in range(2 if st["first"] else 1):                     # 遍数当连续量
            z = solve(np.zeros(nt), np.full(nt, 1e3), z)
            st["x"] = np.clip(z[:nd].reshape(nt, ns) / np.maximum(z[nd:], 1e-9)[:, None], 1.0, ratio)
        n = np.clip(np.round(z[nd:]), 0, None).astype(int)
        for _ in range(2):                                           # 遍数取整后重解走速曲线
            d0 = np.clip(z[:nd].reshape(nt, ns), n[:, None], ratio * n[:, None])
            z = solve(n.astype(float), n.astype(float), np.r_[d0.ravel(), n])
            st["x"] = np.where(n[:, None] > 0, np.clip(z[:nd].reshape(nt, ns) / np.maximum(n, 1)[:, None], 1.0, ratio), 1.0)
        st["z"], st["first"], st["n"] = z, False, n
        st["profile"] = np.array([1.0 / np.sqrt(self._slow_to_limit(1.0 / row ** 2)) for row in st["x"]])
        return st

    # ---------------------------------------------------------------- 连续路径 (mode="path")
    def _move(self, P, Q, step=0.25):
        """喷嘴从 P 静止出发、沿直线走到 Q 停下(先全力加速再全力减速, 不超过 v_top): 路上的点和到达各点的时间。"""
        a, D = self.a_max * 1000.0, float(np.hypot(Q[0] - P[0], Q[1] - P[1]))
        if D < 1e-9:
            return np.zeros((0, 2)), np.zeros(0)
        d_acc = self.v_top ** 2 / (2.0 * a)
        ramp = lambda d: np.where(d <= d_acc, np.sqrt(2.0 * np.maximum(d, 0.0) / a), self.v_top / a + (d - d_acc) / self.v_top)
        s = np.r_[np.arange(step, D, step), D]
        t = np.where(s <= D / 2, ramp(s), 2.0 * float(ramp(np.array(D / 2))) - ramp(D - s))
        return np.column_stack((P[0] + (Q[0] - P[0]) * s / D, P[1] + (Q[1] - P[1]) * s / D)), t

    def _dose_points(self, S, sim, xy):
        """平基板线性模型下, 喷嘴在 xy 的每个点各停 1 ms 留下的高度(求解网格上, 展平)。"""
        cx, cy, g = S["cx"], S["cy"], self.solve_grid
        out, m = np.zeros((cy.size, cx.size)), int(np.ceil(self.R0 / g)) + 1
        for x, y in xy:
            ix, iy = int(round((x - cx[0]) / g)), int(round((y - cy[0]) / g))
            i0, i1, j0, j1 = max(ix - m, 0), min(ix + m + 1, cx.size), max(iy - m, 0), min(iy + m + 1, cy.size)
            if i0 < i1 and j0 < j1:
                out[j0:j1, i0:i1] += sim.flat((cx[i0:i1] - x)[None, :] ** 2 + (cy[j0:j1] - y)[:, None] ** 2)
        return out.ravel()

    def _path_extents(self, S, T):
        """各层各轨道那一笔的起止段号 ext[层, 轨道] = (i0, i1), 不喷的为 -1。这只是初值, 之后 _path_adapt 会调整。"""
        centers = 0.5 * (S["edges"][:-1] + S["edges"][1:])
        line = RegularGridInterpolator((S["cy"], S["cx"]), T, bounds_error=False, fill_value=0.0)(
            np.stack(np.meshgrid(S["tracks"], centers, indexing="ij"), axis=-1))      # 目标在各轨道各段中点的高度
        if self.turn == "loop":                                      # 目标轮廓两侧各多走 turn_out, 在目标外转弯
            m, ns = int(np.ceil(self.turn_out / self.seg)), S["edges"].size - 1
            ext = -np.ones((1, S["tracks"].size, 2), dtype=int)
            for j in range(S["tracks"].size):
                on = np.flatnonzero(line[j] > 0.02 * line.max())
                if on.size >= 2:
                    ext[0, j] = max(on[0] - m, 0), min(on[-1] + 1 + m, ns)
            if (ext[0, :, 0] < 0).all():
                raise ValueError("目标太小: 没有一条轨道经过它")
            return ext, line
        layers = 1 if self.v_slow is None else max(1, int(np.ceil(line.max() / (self.Q / (self.v_slow * self.track_step)))))
        # 掉头处最少也会留下这么高的一堆(停下、换到下一条轨道、再起步所花的时间, 摊在一个喷斑上; 只用来定初值的门槛)
        a = self.a_max * 1000.0
        blob = self.Q * (2.0 * np.sqrt(2.0 * self.R0 / a) + 2.0 * np.sqrt(self.track_step / a)) / (np.pi * self.R0 ** 2)
        ext = -np.ones((layers, S["tracks"].size, 2), dtype=int)
        for l in range(layers):
            level = max(min(blob, 0.5 * line.max()), l * line.max() / layers)
            for j in range(S["tracks"].size):
                on = np.flatnonzero(line[j] >= level)
                if on.size >= 3:
                    ext[l, j] = on[0], on[-1] + 1
        if (ext[0, :, 0] < 0).all():
            raise ValueError("目标太小或太薄: 一次掉头留下的涂层就比它厚")
        return ext, line

    def _path_strokes(self, S, ext):
        """ext -> 按执行顺序排列的笔画。每一层逐条轨道来回走; 第一笔从基板边缘进来, 最后一笔走到基板边缘出去, 其余端点都停下。"""
        if self.turn == "loop":
            return self._loop_strokes(S, ext)
        ns, out = S["edges"].size - 1, []
        for l in range(ext.shape[0]):
            for j in (range(ext.shape[1]) if l % 2 == 0 else range(ext.shape[1] - 1, -1, -1)):
                if ext[l, j, 0] >= 0:
                    out.append(dict(layer=l, track=j, y=float(S["tracks"][j]), i0=int(ext[l, j, 0]), i1=int(ext[l, j, 1]),
                                    zero_lo=True, zero_hi=True))
        forward = S["edges"][out[0]["i0"]] - S["edges"][0] <= S["edges"][-1] - S["edges"][out[0]["i1"]]   # 从近的那一侧进来
        for s in out:
            s["forward"], forward = forward, not forward
        first, last = out[0], out[-1]
        if first["forward"]:
            first["i0"], first["zero_lo"] = 0, False
        else:
            first["i1"], first["zero_hi"] = ns, False
        if last["forward"]:
            last["i1"], last["zero_hi"] = ns, False
        else:
            last["i0"], last["zero_lo"] = 0, False
        return out

    def _loop_strokes(self, S, ext):
        """
        turn="loop" 的笔画顺序: 轨道隔着走(第 1, k+1, 2, k+2, ... 条, k = 轨道数的一半), 相邻两笔方向相反,
        中间在目标外走一个半圆弯。半圆的两端对齐到两笔里伸得更远的那一端; 弯上匀速, 走速取法向加速度 v^2/r = a_max 时的值。
        笔画在弯两端的走速固定为这个值(fix_lo / fix_hi), 第一笔从基板边缘进来, 最后一笔走到基板边缘出去。
        """
        ns = S["edges"].size - 1
        act = [j for j in range(ext.shape[1]) if ext[0, j, 0] >= 0]
        k = (len(act) + 1) // 2
        order = []
        for i in range(k):
            order.append(act[i])
            if i + k < len(act):
                order.append(act[i + k])
        e0 = ext[0, order[0]]
        forward = S["edges"][e0[0]] - S["edges"][0] <= S["edges"][-1] - S["edges"][e0[1]]       # 从近的那一侧进来
        out = []
        for j in order:
            out.append(dict(layer=0, track=j, y=float(S["tracks"][j]), i0=int(ext[0, j, 0]), i1=int(ext[0, j, 1]),
                            forward=forward, zero_lo=False, zero_hi=False, fix_lo=None, fix_hi=None, arc_r=0.0))
            forward = not forward
        a = self.a_max * 1000.0
        for s, t in zip(out[:-1], out[1:]):
            s["arc_r"] = r = abs(t["y"] - s["y"]) / 2.0
            w = min(a * r, self.v_top ** 2)
            if s["forward"]:                                         # 在右侧(x 大的一侧)转弯
                s["i1"] = t["i1"] = max(s["i1"], t["i1"])
                s["fix_hi"] = t["fix_hi"] = w
            else:                                                    # 在左侧转弯
                s["i0"] = t["i0"] = min(s["i0"], t["i0"])
                s["fix_lo"] = t["fix_lo"] = w
        first, last = out[0], out[-1]
        if first["forward"]:
            first["i0"], first["fix_lo"] = 0, None
        else:
            first["i1"], first["fix_hi"] = ns, None
        if last["forward"]:
            last["i1"], last["fix_hi"] = ns, None
        else:
            last["i0"], last["fix_lo"] = 0, None
        return out

    def _path_moves(self, S, strokes):
        """相邻两笔之间的移动, 1 ms 一个点。turn="stop": 上一笔终点停下 -> 下一笔起点停下的直线移动; "loop": 目标外的半圆弯。"""
        ends = lambda s: (S["edges"][s["i0"]], S["edges"][s["i1"]]) if s["forward"] else (S["edges"][s["i1"]], S["edges"][s["i0"]])
        out = []
        if self.turn == "loop":
            for a, b in zip(strokes[:-1], strokes[1:]):
                x_end, side = ends(a)[1], (1.0 if a["forward"] else -1.0)
                r, v = a["arc_r"], np.sqrt(a["fix_hi"] if a["forward"] else a["fix_lo"])
                duration = np.pi * r / v
                th = np.pi * np.arange(0.5 * STEP_TIME_S, duration, STEP_TIME_S) / duration
                yc, sgn = 0.5 * (a["y"] + b["y"]), np.sign(b["y"] - a["y"])
                out.append(np.column_stack((x_end + side * r * np.sin(th), yc - sgn * r * np.cos(th))))
            return out
        for a, b in zip(strokes[:-1], strokes[1:]):
            xy, t = self._move((ends(a)[1], a["y"]), (ends(b)[0], b["y"]))
            marks = np.arange(0.5 * STEP_TIME_S, t[-1], STEP_TIME_S) if t.size else np.zeros(0)
            t, xy = np.r_[0.0, t], np.vstack(((ends(a)[1], a["y"]), xy)) if t.size else np.zeros((1, 2))
            out.append(np.column_stack((np.interp(marks, t, xy[:, 0]), np.interp(marks, t, xy[:, 1]))) if marks.size else np.zeros((0, 2)))
        return out

    def _path_solve(self, S, K, strokes, T, c0, line, warm=None, iters=12, robust=False):
        """
        路径几何(各笔的起止)已定, 解沿途的走速。未知量 w = 各节点(段的端点)走速的平方; 笔画停下的端点固定为 0。
        笔画可以带: seglen(每段长度, 默认 seg), w_cap(每个节点 w 的上限, 例如弯道上 v^2 <= a r),
        a_t(每段允许的切向加速度, 默认 a_max)。
          每段的停留时间  u = 2 seg / (v_a + v_b)      (段内匀加速)
          约束            |w_b - w_a| <= 2 a seg (加速度), w <= v_top^2, 可选的巡航下限 v_slow
          目标            |K u + c0 - T|^2             (平基板线性模型; c0 = 换轨道移动留下的涂层)
                          + path_smooth * sum (同一笔里相邻两段的单遍厚度之差)^2
                          + PATH_ROUGH * sum (节点走速的二阶差分)^2
          (每段的停留时间只取决于两端走速之和, 节点走速一高一低交替对涂层没有影响, 所以要单独压掉)
        约束对 w 是线性的, 只有目标非线性: 高斯-牛顿法, 每步解一个二次规划(_qp), 再沿这个方向做线搜索。
        可行域是凸的, 线搜索不会走出约束。warm: 上一次的解 {(层, 轨道, 节点号): w}。
        robust=True(自动路线用): 约束按行缩放后再解二次规划; 某一步没有改善时不停下, 把允许的步长缩小再试(信赖域)。
        自动路线上相邻几圈只隔 1 mm, 进出基板的几段又走得很快, 不这样做二次规划解不准、优化很早就停住。
        """
        seg, a, ns = self.seg, self.a_max * 1000.0, S["edges"].size - 1
        c, w_max = 2.0 * a * seg, self.v_top ** 2
        off = np.cumsum([0] + [s["i1"] - s["i0"] + 1 for s in strokes])
        fixed, lo_w, w_fix = np.zeros(off[-1], dtype=bool), np.full(off[-1], 2.0 ** 2), np.zeros(off[-1])
        hi_w, c_node, L_seg = np.full(off[-1], w_max), np.zeros(off[-1]), []
        col, na, nb, w = [], [], [], np.zeros(off[-1])
        cover = np.zeros_like(line)
        for s in strokes:
            cover[s["track"], s["i0"]:s["i1"]] += 1
        for k, s in enumerate(strokes):
            n = off[k + 1] - off[k]
            fixed[off[k]], fixed[off[k + 1] - 1] = s["zero_lo"], s["zero_hi"]
            for node, val in ((off[k], s.get("fix_lo")), (off[k + 1] - 1, s.get("fix_hi"))):
                if val is not None:                                  # 接转弯的端点: 走速固定, 附近的节点受加速度限制不能比它慢太多
                    fixed[node], w_fix[node] = True, val
                    lo_w[off[k]:off[k + 1]] = np.maximum(lo_w[off[k]:off[k + 1]], val - c * np.abs(np.arange(off[k], off[k + 1]) - node))
            i = np.arange(s["i0"], s["i1"])
            Lk = np.asarray(s.get("seglen", np.full(i.size, seg)), dtype=float)
            L_seg.append(Lk)
            c_node[off[k]:off[k + 1] - 1] = 2.0 * np.asarray(s.get("a_t", np.full(i.size, a)), dtype=float) * Lk
            if "w_cap" in s:
                hi_w[off[k]:off[k + 1]] = np.minimum(hi_w[off[k]:off[k + 1]], s["w_cap"])
            col.append(s["track"] * ns + i); na.append(off[k] + i - s["i0"]); nb.append(off[k] + i - s["i0"] + 1)
            # 初值: 这一层在这里该喷多厚 -> 走速
            thick = np.maximum(line[s["track"], i] / cover[s["track"], i], 1e-6)
            v = np.clip(self.Q / (thick * self.track_step), 2.0, self.v_top)
            w[off[k]:off[k + 1]] = np.r_[v[0], 0.5 * (v[:-1] + v[1:]), v[-1]] ** 2
            if warm is not None:
                for e in range(n):
                    w[off[k] + e] = warm.get((s["layer"], s["track"], s["i0"] + e), w[off[k] + e])
            if self.v_slow is not None:                              # 巡航下限: 离停下的端点足够远的节点
                r = int(np.ceil(self.v_slow ** 2 / c)) + 1
                far = np.ones(n, dtype=bool)
                if s["zero_lo"]:
                    far[:r] = False
                if s["zero_hi"]:
                    far[n - r:] = False
                lo_w[off[k]:off[k + 1]][far] = self.v_slow ** 2
        col, na, nb, L_seg = np.concatenate(col), np.concatenate(na), np.concatenate(nb), np.concatenate(L_seg)
        lo_w = np.minimum(lo_w, hi_w)
        free = np.flatnonzero(~fixed)
        pos = -np.ones(off[-1], dtype=int)
        pos[free] = np.arange(free.size)

        def feasible(w):
            w = np.clip(w, lo_w, hi_w)
            w[fixed] = w_fix[fixed]
            for k in range(len(strokes)):
                w[off[k]:off[k + 1]] = self._slow_to_limit(w[off[k]:off[k + 1]], dp=c_node[off[k]:off[k + 1] - 1])
            return w

        def dwell(w):
            v = np.sqrt(w)
            return np.where(v[na] + v[nb] > 0, 2.0 * L_seg / np.maximum(v[na] + v[nb], 1e-12), 2.0 * np.sqrt(L_seg / a))

        Kc = K[:, col]
        H, g0 = (Kc.T @ Kc).tocsc(), Kc.T @ (c0 - T.ravel())
        if self.path_smooth > 0:
            first = np.concatenate([np.arange(off[k] - k, off[k + 1] - k - 2) for k in range(len(strokes))])   # 同一笔里后面还有一段的段
            r = np.arange(first.size)
            Du = sparse.csr_matrix((np.r_[-np.ones(first.size), np.ones(first.size)], (np.r_[r, r], np.r_[first, first + 1])),
                                   shape=(first.size, col.size))
            H = (H + self.path_smooth * (self.Q / (seg * self.track_step)) ** 2 * (Du.T @ Du)).tocsc()
        mid = np.concatenate([np.arange(off[k] + 1, off[k + 1] - 1) for k in range(len(strokes))])      # 每一笔的内部节点
        r = np.arange(mid.size)
        D2 = sparse.csr_matrix((np.r_[np.ones(mid.size), -2.0 * np.ones(mid.size), np.ones(mid.size)],
                                (np.r_[r, r, r], np.r_[mid - 1, mid, mid + 1])), shape=(mid.size, off[-1]))
        R2 = (PATH_ROUGH * (D2.T @ D2)).tocsr()

        def cost(w):
            u, v = dwell(w), np.sqrt(w)
            return float(u @ (H @ u) + 2.0 * (u @ g0) + v @ (R2 @ v))

        w = feasible(w)
        pair_a = np.concatenate([np.arange(off[k], off[k + 1] - 1) for k in range(len(strokes))])
        pair_a = pair_a[~(fixed[pair_a] & fixed[pair_a + 1])]
        eye = sparse.identity(free.size, format="csr")
        tr = 1.0                                                     # 信赖域: 每步允许的相对变化的倍数(只在 robust 时变化)
        for _ in range(iters):
            u, v = dwell(w), np.sqrt(w)
            f0, scale = cost(w), np.maximum(w, 30.0 ** 2)            # 变量按自身大小缩放: w = w0 + scale * delta
            d = np.maximum(v[na] + v[nb], 1e-9)
            rows, cols, vals = [], [], []
            for node in (na, nb):                                    # du / dw = -L / (v (v_a + v_b)^2)
                ok = ~fixed[node]
                rows.append(np.flatnonzero(ok)); cols.append(pos[node[ok]])
                vals.append(-L_seg[ok] / (v[node[ok]] * d[ok] ** 2) * scale[node[ok]])
            J = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(col.size, free.size))
            Jv = sparse.csr_matrix((scale[free] / (2.0 * v[free]), (free, np.arange(free.size))), shape=(off[-1], free.size))   # dv / dw
            P = (2.0 * (J.T @ H @ J + Jv.T @ R2 @ Jv)).tocsc()
            P = P + (1e-6 * P.diagonal().mean() + 1e-12) * sparse.identity(free.size, format="csc")
            q = 2.0 * (J.T @ (H @ u + g0) + Jv.T @ (R2 @ v))
            m, gap = pair_a.size, w[pair_a + 1] - w[pair_a]
            r = np.arange(m)
            D = sparse.csr_matrix((np.r_[scale[pair_a + 1][~fixed[pair_a + 1]], -scale[pair_a][~fixed[pair_a]]],
                                   (np.r_[r[~fixed[pair_a + 1]], r[~fixed[pair_a]]],
                                    np.r_[pos[pair_a + 1][~fixed[pair_a + 1]], pos[pair_a][~fixed[pair_a]]])), shape=(m, free.size))
            lo = np.r_[np.maximum((lo_w[free] - w[free]) / scale[free], -0.6 * tr), -c_node[pair_a] - gap]
            hi = np.r_[np.minimum((hi_w[free] - w[free]) / scale[free], 1.5 * tr), c_node[pair_a] - gap]
            hi = np.maximum(hi, lo)
            A = sparse.vstack([eye, D]).tocsr()
            if robust:                                               # 每行约束除以自身的范数
                rn = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
                rn[rn == 0] = 1.0
                A, lo, hi = sparse.diags(1.0 / rn) @ A, lo / rn, hi / rn
            delta = _qp(P, q, A.tocsc(), lo, hi, np.zeros(free.size), iters=600)
            step = np.zeros(off[-1])
            step[free] = scale[free] * delta
            for alpha in ALPHAS:
                trial = feasible(w + alpha * step)
                if cost(trial) < f0 - 1e-6 * abs(f0):
                    w = trial
                    tr = min(1.0, 2.0 * tr)
                    break
            else:
                if robust and tr > 1e-3:
                    tr *= 0.25
                    continue
                break
        u = dwell(w)
        for k, s in enumerate(strokes):
            s["w"] = w[off[k]:off[k + 1]].copy()
            s["dwell"] = u[off[k] - k:off[k + 1] - k - 1].copy()
        resid = T.ravel() - (Kc @ u + c0)
        return float(resid @ resid), resid

    def _path_adapt(self, S, ext, strokes, resid, tol):
        """
        调整各笔停下的那一端: 端点周围喷多了(掉头留下的一堆落在不需要的地方)就往里缩一段, 端点外侧还欠着就往外伸一段。
        返回新的 ext 和改动的端点数。turn="loop" 时端点都在目标外, 不调整。
        """
        if self.turn == "loop":
            return ext, 0
        cx, cy = S["cx"], S["cy"]
        R = resid.reshape(cy.size, cx.size)
        ns, new, changed = S["edges"].size - 1, ext.copy(), 0

        def mean_at(x, y, radius=2.5):
            jj, ii = np.flatnonzero(np.abs(cy - y) <= radius), np.flatnonzero(np.abs(cx - x) <= radius)
            if jj.size == 0 or ii.size == 0:
                return 0.0
            near = (cx[ii][None, :] - x) ** 2 + (cy[jj][:, None] - y) ** 2 <= radius ** 2
            return float(R[np.ix_(jj, ii)][near].mean()) if near.any() else 0.0

        for s in strokes:
            l, j = s["layer"], s["track"]
            for which, stop, sign in ((0, s["zero_lo"], -1.0), (1, s["zero_hi"], 1.0)):
                if not stop:
                    continue
                x = S["edges"][s["i0"] if which == 0 else s["i1"]]
                i0, i1 = new[l, j]
                if mean_at(x, s["y"]) < -tol and i1 - i0 > 3:           # 往里缩
                    new[l, j, which] += 1 if which == 0 else -1
                    changed += 1
                elif mean_at(x + sign * 3.0, s["y"]) > tol and (i0 > 0 if which == 0 else i1 < ns):   # 往外伸
                    new[l, j, which] += -1 if which == 0 else 1
                    changed += 1
        return new, changed

    def _path_points(self, S, strokes, moves):
        """整条路径 -> 1 ms 一个点的轨迹 (N,3): x, y, 层号。笔画里每段匀加速; 进出基板时基板外的那一小段同 _beyond_edge。"""
        a, xs, ys, ts, ls, t0 = self.a_max * 1000.0, [], [], [], [], 0.0
        for k, s in enumerate(strokes):
            e, w = S["edges"][s["i0"]:s["i1"] + 1], s["w"]
            if not s["forward"]:
                e, w = e[::-1], w[::-1]
            v, step = np.sqrt(w), 1.0 if s["forward"] else -1.0
            if k == 0 and v[0] > 0:                                  # 进入基板前
                d = self._beyond_edge(v[0])[::-1]
                xs.append(e[0] - step * d); ys.append(np.full(d.size, s["y"])); ls.append(np.full(d.size, s["layer"]))
                ts.append(t0 + STEP_TIME_S * (np.arange(d.size) + 1.0)); t0 += STEP_TIME_S * d.size
            frac = np.arange(1, 5) / 4.0
            for i in range(e.size - 1):
                length, va, vb = abs(e[i + 1] - e[i]), v[i], v[i + 1]
                f = frac * length
                if va + vb <= 0:                                     # 两头都停: 半程加速, 半程减速
                    t = np.where(f <= length / 2, np.sqrt(2.0 * f / a), 2.0 * np.sqrt(length / a) - np.sqrt(2.0 * (length - f) / a))
                else:
                    acc = (vb * vb - va * va) / (2.0 * length)
                    t = f / va if abs(acc) < 1e-9 else (np.sqrt(np.maximum(va * va + 2.0 * acc * f, 0.0)) - va) / acc
                xs.append(e[i] + step * f); ys.append(np.full(4, s["y"])); ls.append(np.full(4, s["layer"]))
                ts.append(t0 + t); t0 += t[-1]
            if k == len(strokes) - 1 and v[-1] > 0:                  # 离开基板后
                d = self._beyond_edge(v[-1])
                xs.append(e[-1] + step * d); ys.append(np.full(d.size, s["y"])); ls.append(np.full(d.size, s["layer"]))
                ts.append(t0 + STEP_TIME_S * (np.arange(d.size) + 1.0)); t0 += STEP_TIME_S * d.size
            if k < len(moves) and len(moves[k]):                     # 停下后移到下一笔的起点
                mv = moves[k]
                xs.append(mv[:, 0]); ys.append(mv[:, 1]); ls.append(np.full(len(mv), s["layer"]))
                ts.append(t0 + STEP_TIME_S * (np.arange(len(mv)) + 0.5)); t0 += STEP_TIME_S * len(mv)
        x, y, t, layer = map(np.concatenate, (xs, ys, ts, ls))
        marks = np.arange(0.5 * STEP_TIME_S, t[-1], STEP_TIME_S)
        idx = np.clip(np.searchsorted(t, marks), 0, t.size - 1)
        return np.column_stack((np.interp(marks, t, x), np.interp(marks, t, y), layer[idx]))

    def _plan_path(self, S, sim, K):
        """
        喷枪全程出粉、走速可以低于 v_min 时的规划: 一条连续路径。
        从基板边缘沿第一条轨道进来, 在目标范围内逐条轨道来回走(每一笔两头都停下, 停下后移到下一笔的起点),
        最后沿最后一条轨道走到基板边缘出去。进出、掉头、换轨道的沉积全部计入。
        交替做两件事直到不再改善: 解沿途走速(_path_solve); 调整各笔的起止(_path_adapt)。
        之后用快速前向模型执行整条路径, 用误差修正目标重解 refine 次。
        """
        T, k = S["T"], S["k"]
        ext, line = self._path_extents(S, T)
        best, T_eff, warm = None, T.copy(), None
        for r in range(self.refine + 1):
            trials = 8 if r == 0 else 2
            strokes = self._path_strokes(S, ext)
            moves = self._path_moves(S, strokes)
            c0 = self._dose_points(S, sim, np.vstack(moves)) if moves else np.zeros(T.size)
            cost, resid = self._path_solve(S, K, strokes, T_eff, c0, line, warm)
            for _ in range(trials):
                cand, changed = self._path_adapt(S, ext, strokes, resid, 0.03 * T.max())
                if not changed:
                    break
                keep = {(s["layer"], s["track"], s["i0"] + e): v for s in strokes for e, v in enumerate(s["w"])}
                strokes2 = self._path_strokes(S, cand)
                moves2 = self._path_moves(S, strokes2)
                c2 = self._dose_points(S, sim, np.vstack(moves2)) if moves2 else np.zeros(T.size)
                cost2, resid2 = self._path_solve(S, K, strokes2, T_eff, c2, line, keep, iters=6)
                if cost2 >= cost * (1.0 - 1e-3):
                    break
                ext, strokes, moves, cost, resid = cand, strokes2, moves2, cost2, resid2
            warm = {(s["layer"], s["track"], s["i0"] + e): v for s in strokes for e, v in enumerate(s["w"])}
            pts = self._path_points(S, strokes, moves)
            h, z, A = self._simulate(sim, pts)
            pts = self._with_motion(pts, z, A)
            err = self._err(S, h)
            if best is None or err < best["rmse"]:
                ns = S["edges"].size - 1
                U = [np.zeros((ext.shape[0], ns)) for _ in range(S["tracks"].size)]
                for s in strokes:
                    U[s["track"]][s["layer"], s["i0"]:s["i1"]] = s["dwell"]
                best = dict(S=S, U=U, strokes=[dict(s) for s in strokes], pts=pts, h=h, rmse=err, method="raster",
                            t=np.array([u.sum(axis=0) for u in U]), move_time=sum(len(m) for m in moves) * STEP_TIME_S)
            T_eff = np.clip(T_eff + (T - h[::k, ::k]), 0.0, None)
        return best

    # ---------------------------------------------------------------- 轨迹优化 (mode="auto")
    def _plan_motion(self, S, sim):
        """
        一次求出整条喷嘴轨迹(运动规划):
          轨迹 = 时间上的均匀三次 B 样条(控制点每 MOTION_DT 一个), 未知量是全部控制点的位置和整条轨迹的时间尺度, 所以路径
          的形状和沿途走多快一起优化。控制点的二阶差分 / dt^2 就是曲线在节点处的加速度, 节点之间是它们的线性插值, 所以
          约束住控制点就约束住了整条曲线(转弯也在里面, 不用另加弯道限速)。约束的是喷嘴端点的真实加速度:
          |路径的加速度 + 喷嘴抬高和转喷头带来的加速度| <= MOTION_MARGIN * a_total。
          目标: 沉积高度和目标的均方误差。沉积用平基板上的线性模型(_GridDeposit, FFT 卷积, 解析梯度), 乘上增益图、加上
          残差场, 让它和上一轮的仿真结果完全一致(斜面、喷头倾斜、入射角、沿法向生长都在仿真里); 求解: 增广拉格朗日 +
          L-BFGS-B。
        步骤:
          1. 起点(_motion_start): 两个笔画方向 —— 掉头次数最少的(_pass_direction)和横跨形状长轴的 —— 各生成一条平行笔画
             路线、解一次走速, 再在线性模型上做一次轨迹优化(不仿真, 几秒)。取模型误差小的; 两者差不到 MOTION_DIR_TIE 时取
             横跨长轴的(线性模型不含斜坡效应, 而斜坡效应偏向笔画横穿斜坡)。
          2. 仿真这条轨迹, 然后 MOTION_ROUNDS 轮 "按当前模型优化 -> 仿真 -> 更新增益图、残差场和喷嘴的抬高/转头运动"。
             保留误差最小的一轮(起点本身已满足加速度约束, 也算一轮); 某一轮变差, 就回到最好的一轮, 模型修正取平均再试。
        """
        foot = self._footprint(S)
        T, k = S["T"], S["k"]
        dep = _GridDeposit(sim, S["cx"], S["cy"])
        nref = float((T > 0.02 * T.max()).sum())
        th_cross, th_turn = self._principal_angle(foot) + np.pi / 2, self._pass_direction(foot)
        starts = [self._motion_start(S, sim, foot, th_cross, dep, nref)]
        if abs((th_turn - th_cross + np.pi / 2) % np.pi - np.pi / 2) > np.radians(1.0):
            starts.append(self._motion_start(S, sim, foot, th_turn, dep, nref))
        st = starts[0]
        if len(starts) > 1 and starts[1]["model_rmse"] < starts[0]["model_rmse"] * (1.0 - MOTION_DIR_TIE):
            st = starts[1]
        Q, ldt, n_ctrl, spans, dt0 = st["Q"], st["ldt"], st["n_ctrl"], st["spans"], st["dt0"]
        samples, D2, fixed = st["samples"], st["D2"], st["fixed"]

        def model_from(h, z, A, Qr, ldt_r):
            """让线性模型和这次仿真一致: 增益图 eta、残差场 delta、喷嘴抬高/转头在各节点的二阶差分 dE。"""
            dt = dt0 * np.exp(ldt_r)
            H = dep.height(samples @ Qr, dt / MOTION_SUB)
            eta = self._gain_map(h[::k, ::k], H)
            E = self._extra_motion(z, A)
            tk = (np.arange(-1, spans + 2) * dt) / STEP_TIME_S - 0.5   # 节点时刻(前后各多一个)对应的 1 ms 序号
            Ek = np.column_stack([np.interp(tk, np.arange(len(E)), E[:, i]) for i in range(3)])
            return dict(eta=eta, delta=h[::k, ::k] - eta * H, dE=Ek[:-2] - 2.0 * Ek[1:-1] + Ek[2:])

        def run(Qr, ldt_r):
            pts = self._motion_points(Qr, n_ctrl, dt0 * np.exp(ldt_r))
            acc = np.zeros((len(pts), 3))
            acc[1:-1, :2] = np.diff(pts[:, :2], 2, axis=0) / STEP_TIME_S ** 2
            h, z, A = self._simulate(sim, pts, path_acc=acc)
            return dict(rmse=self._err(S, h), pts=self._with_motion(pts, z, A), h=h, Q=Qr, ldt=ldt_r, model=model_from(h, z, A, Qr, ldt_r))

        best = run(Q, ldt)
        cur, history = best["model"], [best["rmse"]]
        for _ in range(MOTION_ROUNDS):
            Q, ldt = self._motion_optimize(dep, samples, D2, Q, ldt, dt0, fixed, cur["eta"], T - cur["delta"], cur["dE"], nref)
            res = run(Q, ldt)
            history.append(res["rmse"])
            if res["rmse"] < best["rmse"]:
                best, cur = res, res["model"]
            else:                                                    # 变差了: 回到最好的一轮, 模型修正取平均
                Q, ldt = best["Q"], best["ldt"]
                cur = {key: 0.5 * (best["model"][key] + res["model"][key]) for key in ("eta", "delta", "dE")}
        Q, dt = best["Q"], dt0 * np.exp(best["ldt"])
        knots = _bspline_matrix(n_ctrl, np.arange(spans + 1, dtype=float)) @ Q
        vel = (Q[2:] - Q[:-2]) / (2.0 * dt)                          # 各节点的速度(B 样条的导数)
        stroke = dict(layer=0, track=0, nodes=knots, seglen=np.hypot(*np.diff(knots, axis=0).T), w=np.sum(vel * vel, axis=1),
                      dwell=np.full(spans, dt))
        return dict(S=S, strokes=[stroke], pts=best["pts"], h=best["h"], rmse=best["rmse"], method="motion",
                    node_t=np.arange(spans + 1) * dt, history=history, route_kind="lines", route_theta=st["theta"],
                    loops=st["pieces"], foot=foot,
                    starts={f"{np.degrees(s_['theta']) % 180:.0f}°/{s_['pieces']} 段": s_["model_rmse"] for s_ in starts})

    def _motion_start(self, S, sim, foot, theta, dep, nref):
        """一个起点: 沿 theta 的平行笔画路线 + 平基板上解一次走速 -> 拟合成 B 样条 -> 在线性模型上优化(不仿真)。"""
        T = S["T"]
        job = self._route_job(S, sim, foot, "lines", theta)
        self._path_solve(job["S2"], job["K"], [job["stroke"]], T, np.zeros(T.size), job["line"], None, iters=40, robust=True)
        pts0, _ = self._route_points(job["stroke"])
        spans = max(4, int(round(len(pts0) * STEP_TIME_S / MOTION_DT)))
        n_ctrl, dt0 = spans + 3, len(pts0) * STEP_TIME_S / spans
        fit = _bspline_matrix(n_ctrl, (np.arange(len(pts0)) + 0.5) * STEP_TIME_S / dt0)
        D2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n_ctrl - 2, n_ctrl)).tocsr()
        Q = splu((fit.T @ fit + 1e-6 * (D2.T @ D2)).tocsc()).solve(np.asarray(fit.T @ pts0[:, :2]))
        samples = _bspline_matrix(n_ctrl, np.repeat(np.arange(spans), MOTION_SUB)
                                  + np.tile((np.arange(MOTION_SUB) + 0.5) / MOTION_SUB, spans))
        fixed = np.zeros(n_ctrl, dtype=bool)
        fixed[:2] = fixed[-2:] = True                                # 起点和终点(基板外)的位置和速度不动
        Q, ldt = self._motion_optimize(dep, samples, D2, Q, 0.0, dt0, fixed, np.ones_like(T), T, np.zeros((n_ctrl - 2, 3)), nref)
        rows = (S["cy"] >= S["band"][0] - 1e-9) & (S["cy"] <= S["band"][1] + 1e-9)
        H = dep.height(samples @ Q, dt0 * np.exp(ldt) / MOTION_SUB)
        return dict(theta=float(theta), pieces=len(self._pass_lines(foot, theta)),
                    Q=Q, ldt=ldt, n_ctrl=n_ctrl, spans=spans, dt0=dt0, samples=samples, D2=D2, fixed=fixed,
                    model_rmse=float(np.sqrt(np.mean((H[rows] - T[rows]) ** 2))))

    def _pass_direction(self, foot):
        """
        初始路线的笔画方向: 每隔 MOTION_DIR_STEP 度生成一次平行笔画, 取段数最少的方向(段数 = 掉头和连接的次数; 每次掉头
        都要减速, 粉照出, 会多喷)。段数相同时取最接近形状长轴的。只用几何, 不用仿真。
        """
        axis = self._principal_angle(foot)
        best = None
        for th in np.radians(np.arange(0.0, 180.0, MOTION_DIR_STEP)):
            off = abs((th - axis + np.pi / 2) % np.pi - np.pi / 2)  # 和长轴的夹角
            key = (len(self._pass_lines(foot, th)), off)
            if best is None or key < best[0]:
                best = (key, float(th))
        return best[1]

    @staticmethod
    def _gain_map(h_sim, H_lin):
        """仿真高度 / 线性模型高度, 只在线性模型有沉积的地方算, 平滑(约 1 mm)后限制在 0.3-2, 其余地方为 1。"""
        from scipy.ndimage import gaussian_filter
        on = H_lin > 0.05 * H_lin.max()
        wgt = gaussian_filter(on.astype(float), 2.0)
        eta = gaussian_filter(np.where(on, h_sim / np.maximum(H_lin, 1e-9), 0.0), 2.0) / np.maximum(wgt, 1e-9)
        return np.clip(np.where(wgt > 0.05, eta, 1.0), 0.3, 2.0)

    def _motion_points(self, Q, n_ctrl, dt):
        """B 样条轨迹 -> 1 ms 一个点 (N,3): x, y, 层号(0)。"""
        n = int((n_ctrl - 3) * dt / STEP_TIME_S)
        P = _bspline_matrix(n_ctrl, (np.arange(n) + 0.5) * STEP_TIME_S / dt) @ Q
        return np.column_stack((P, np.zeros(n)))

    def _motion_optimize(self, dep, samples, D2, Q, ldt, dt0, fixed, eta, target, dE, nref):
        """
        min 0.5 |eta * 线性沉积(Q, dt) - target|^2 / nref, 每个节点两条约束(c = MOTION_MARGIN * a_total * dt^2):
        |[D2 Q, 0] + dE| <= c(喷嘴端点 = 路径 + 抬高/转头)和 |D2 Q| <= c(路径本身; 这样之后再把抬高/转头平滑掉, 端点也不会超)。
        控制点在基板外扩一个喷斑半径的范围内, 时间尺度每轮最多变 1.5 倍。增广拉格朗日 + L-BFGS-B。返回 (Q, log 时间尺度)。
        """
        from scipy.optimize import minimize
        free = ~fixed
        x0p, x1p, y0p, y1p = self.plate
        pad = self.R0 + 2.0
        ts = float(np.sqrt(2 * free.sum()))                         # 时间尺度变量放大 ts 倍: 它的梯度是所有点的和, 不放大的话
        bounds = ([(x0p - pad, x1p + pad), (y0p - pad, y1p + pad)] * int(free.sum())   # 比单个控制点大几千倍, L-BFGS 收敛极慢
                  + [(ts * (ldt - np.log(1.5)), ts * (ldt + np.log(1.5)))])
        amax = MOTION_MARGIN * self.a_total * 1000.0
        size = dep.nx * dep.ny

        def unpack(x):
            Qn = Q.copy()
            Qn[free] = x[:-1].reshape(-1, 2)
            return Qn, dt0 * np.exp(x[-1] / ts)

        nk = D2.shape[0]

        def accel(Qn, dt):
            """两组约束叠在一起: 前 nk 行是喷嘴端点(路径 + dE), 后 nk 行是路径本身。"""
            A2 = D2 @ Qn
            A3 = np.vstack((np.column_stack((A2, np.zeros(nk))) + dE, np.column_stack((A2, np.zeros(nk)))))
            return A3, np.sum(A3 * A3, axis=1) / (amax * dt * dt) ** 2

        def make(mu, rho):
            def fun(x):
                Qn, dt = unpack(x)
                wgt = dt / MOTION_SUB
                idx, w, wx, wy = dep.stencil(samples @ Qn)
                H = eta * dep.conv(np.bincount(idx.ravel(), (w * wgt).ravel(), minlength=size).reshape(dep.ny, dep.nx))
                r = H - target
                F = 0.5 * np.sum(r * r) / nref
                gR = (dep.conv(eta * r).ravel() / nref)[idx]
                gQ = samples.T @ (wgt * np.column_stack((np.sum(gR * wx, axis=1), np.sum(gR * wy, axis=1))))
                g_dt = np.sum(r * H) / nref
                A3, a2 = accel(Qn, dt)
                z = np.maximum(0.0, a2 - 1.0 + mu / rho)
                F += 0.5 * rho * np.sum(z * z) + 0.5 * MOTION_LAM * np.mean(a2)
                c = (2.0 * rho * z + MOTION_LAM / len(a2)) / (amax * dt * dt) ** 2
                gA = c[:, None] * A3[:, :2]
                gQ = gQ + D2.T @ (gA[:nk] + gA[nk:])
                g_dt += np.sum((rho * z + 0.5 * MOTION_LAM / len(a2)) * (-4.0 * a2))
                return F, np.r_[gQ[free].ravel(), g_dt / ts]
            return fun

        mu, rho, x = np.zeros(2 * nk), 10.0, np.r_[Q[free].ravel(), ldt * ts]
        for _ in range(10):
            x = minimize(make(mu, rho), x, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=MOTION_ITERS, maxcor=20)).x
            Qn, dt = unpack(x)
            a2 = accel(Qn, dt)[1]
            mu = np.maximum(0.0, mu + rho * (a2 - 1.0))
            if np.sqrt(a2.max()) - 1.0 < 2e-3:
                break
            rho *= 4.0
        return Qn, float(x[-1] / ts)

    # ---------------------------------------------------------------- 自动路线 (mode="routes", 对比用)
    def _footprint(self, S):
        """目标轮廓(shapely 多边形, 可以带洞、可以几块): 目标高度超过最高处 AUTO_FOOT 倍的区域。"""
        from contourpy import FillType, contour_generator
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        T = S["T_fine"]
        points, offsets = contour_generator(S["fx"], S["fy"], T, fill_type=FillType.OuterOffset).filled(
            AUTO_FOOT * float(T.max()), np.inf)
        polys = []
        for p, o in zip(points, offsets):
            rings = [p[o[i]:o[i + 1]] for i in range(len(o) - 1)]
            if len(rings[0]) >= 4:
                polys.append(Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4]))
        return unary_union(polys).buffer(0)

    def _rings(self, foot):
        """
        轮廓逐层往里缩: 第一层缩 track_step/2, 以后每层再缩 track_step; 每层多边形的边界(外边和洞边)各是一圈路径。
        最后剩下的细芯(比一个间距窄、但离最内一圈超过半个间距)也补上它的边界。带洞、分叉、几块分开的形状都适用。
        """
        s = self.track_step

        def rings_of(geom):
            out = []
            for poly in getattr(geom, "geoms", [geom]):
                if poly.is_empty or poly.geom_type != "Polygon":
                    continue
                for ring in (poly.exterior, *poly.interiors):
                    if ring.length >= 3.0:
                        out.append(np.asarray(ring.coords)[:-1])
            return out

        rings, d, last = [], 0.5 * s, None
        while True:
            inner = foot.buffer(-d)
            if inner.is_empty:
                break
            rings += rings_of(inner)
            last, d = d, d + s
        if last is not None:
            core = foot.buffer(-(last + 0.5 * s))
            if not core.is_empty:
                rings += rings_of(core)
        return [_smooth_closed(r) for r in rings if len(r) >= 3]

    def _route(self, S, foot, pieces):
        """
        把各段路径串成一条连续路线(喷枪全程出粉, 所以中间不能断)。pieces = [(点 (N,2), 是否闭合)]:
          闭合的圈可以从任意点进, 绕一圈(圈够大时最后 AUTO_SKIP 个点不走, 提前斜着换到下一段);
          开放的笔画只能从一头进、走到另一头。
        入口: 顺着某一点的切线方向从基板边直线进来(哪条边、什么方向都行; 开放笔画只能从两头进), 不用拐弯;
        选进来的直线最短、经过目标最少的那个点(每经过目标 1 mm 按多走 AUTO_CROSS mm 算)。
        之后每走完一段, 去离得最近(沿目标内部量)的下一段; 连接线在目标轮廓里走最短路(网格上的 Dijkstra),
        斜着接上、不折返, 不跨空白处; 只有几块分开的形状之间才走直线。
        出口: 同样顺着某一点的切线直线出去; 选 "从当前位置连过去的距离 + 出去的直线长度 + 经过目标的惩罚 + 拐弯" 最小的点
        (在目标附近和进来的直线挨得很近的部分也按经过目标算, 免得进出两条线的沉积叠在一处)。
        """
        import shapely
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial import cKDTree
        from shapely.geometry import LineString
        x0, x1, y0, y1 = self.plate
        cx, cy, g = S["cx"], S["cy"], self.solve_grid
        X, Y = np.meshgrid(cx, cy)
        inside = shapely.contains_xy(foot.buffer(0.5 * g), X, Y)
        node = -np.ones(inside.shape, dtype=int)
        node[inside] = np.arange(int(inside.sum()))
        ny, nx = node.shape
        rows, cols, wts = [], [], []
        for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):                # 8 邻接
            i0, i1 = max(0, -di), nx - max(0, di)
            A, B = node[:ny - dj, i0:i1], node[dj:, i0 + di:i1 + di]
            ok = (A >= 0) & (B >= 0)
            rows.append(A[ok]); cols.append(B[ok]); wts.append(np.full(int(ok.sum()), g * np.hypot(dj, di)))
        n = int(inside.sum())
        graph = sparse.csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        cell_xy = np.column_stack((X[inside], Y[inside]))
        tree = cKDTree(cell_xy)
        fat, inner = foot.buffer(0.3), foot.buffer(-0.5)

        def connector(p, q, pred, src):
            """p -> q 的连接线(不含 p, 含 q)。"""
            if np.hypot(*(q - p)) < 1e-9:
                return np.zeros((0, 2))
            if fat.contains(LineString([p, q])):
                return _densify(np.array([p, q]), 1.0)[1:]
            t, chain = int(tree.query(q)[1]), []
            while t != src and t >= 0:
                chain.append(t)
                t = pred[t]
            if t < 0:                                                    # 不连通: 只能直线过去
                return _densify(np.array([p, q]), 1.0)[1:]
            line = LineString(np.vstack((p, cell_xy[chain[::-1]], q))).simplify(0.4)
            return _densify(np.asarray(line.coords), 1.0)[1:]

        def unit(v):
            return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

        def tangents(R, closed):
            if closed:
                return unit(np.roll(R, -1, axis=0) - np.roll(R, 1, axis=0))
            return unit(np.gradient(R, axis=0))

        def angle(u, v):
            return float(np.arccos(np.clip(np.dot(u, v) / max(np.hypot(*u) * np.hypot(*v), 1e-12), -1.0, 1.0)))

        def walk(R, closed):
            """走完一段: 闭合的圈从 R[0] 出发, 圈够大时最后 AUTO_SKIP 个点不走; 开放的笔画走到头。返回走过的点和最后两个点。"""
            if not closed:
                return R[1:], R[-1].copy(), R[-2].copy()
            if len(R) > 2 * AUTO_SKIP + 6:
                part = R[1:len(R) - AUTO_SKIP + 1]
                return part, part[-1].copy(), part[-2].copy()
            part = np.vstack((R[1:], R[:1]))
            return part, R[0].copy(), R[-1].copy()

        def angles(u, v):
            return np.arccos(np.clip(np.sum(u * v, axis=-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-12),
                                     -1.0, 1.0))

        def to_plate(p, u):
            """从 p 沿单位方向 u 走到基板边的距离(按行)。"""
            with np.errstate(divide="ignore", invalid="ignore"):
                lx = np.where(u[:, 0] > 1e-9, (x1 - p[:, 0]) / u[:, 0], np.where(u[:, 0] < -1e-9, (x0 - p[:, 0]) / u[:, 0], np.inf))
                ly = np.where(u[:, 1] > 1e-9, (y1 - p[:, 1]) / u[:, 1], np.where(u[:, 1] < -1e-9, (y0 - p[:, 1]) / u[:, 1], np.inf))
            return np.maximum(np.minimum(lx, ly), 0.0)

        def crossing(a, b):
            """线段 a -> b(按行)经过目标(轮廓往里缩 0.5 mm)的长度。"""
            return shapely.length(shapely.intersection(shapely.linestrings(np.stack((a, b), axis=1)), inner))

        def ends(k, leave=False):
            """第 k 段上可以开始走(leave=True: 可以离开)的点和方向: 闭合的圈每个点两个方向都行; 开放的笔画只有两头,
            方向是从那一头走进笔画(leave=True: 从那一头沿笔画走出去)。"""
            R, closed = pieces[k]
            if closed:
                t, idx = tangents(R, True), np.arange(len(R))
                return np.r_[idx, idx], np.vstack((t, -t))
            t = unit(np.array([R[1] - R[0], R[-2] - R[-1]]))
            return np.array([0, len(R) - 1]), (-t if leave else t)

        def order_open():
            """
            开放笔画的顺序和方向。端点 u = 2k + e(第 k 笔的头 e=0 / 尾 e=1)。代价 = 进来的直线 + 相邻两笔之间的连接
            (目标内部最短路的长度 + 拐弯) + 出去的估计。从进来代价最小的 AUTO_STARTS 个端点各贪心排一遍, 每遍再交替做
            2-opt(把中间一串倒过来走, 每笔也掉头; 连接代价两个方向相同, 所以只看两头)和 or-opt(把连着的 1-3 笔挪到别处)
            到总代价不再下降, 取最好的一遍。返回每笔进入的端点。
            """
            n = len(pieces)
            Pe = np.array([[R[0], R[-1]] for R, _ in pieces]).reshape(-1, 2)
            Dn = unit(np.array([[R[1] - R[0], R[-2] - R[-1]] for R, _ in pieces]).reshape(-1, 2))   # 从端点 u 走进这一笔的方向
            cells = tree.query(Pe)[1]
            G = dijkstra(graph, directed=False, indices=cells)[:, cells]
            link = Pe[None, :, :] - Pe[:, None, :]
            eu = np.hypot(link[..., 0], link[..., 1])
            G = np.where(np.isfinite(G), G, 1e6 + eu)
            turn = np.where(eu < 1e-9, angles(-Dn[:, None, :], Dn[None, :, :]),
                            angles(-Dn[:, None, :], link) + angles(link, Dn[None, :, :]))
            C = G + AUTO_TURN * turn                                 # 从端点 u 离开, 到端点 v 进入
            lam = to_plate(Pe, -Dn)                                  # 从端点 u 进来/出去的直线(同一条线)
            X = lam + AUTO_CROSS * crossing(Pe - lam[:, None] * Dn, Pe)
            Xe = (G + X[None, :]).min(axis=1)                        # 从端点 u 离开后连到某个端点再出去
            def total(t):
                t = np.asarray(t)
                return X[t[0]] + C[t[:-1] ^ 1, t[1:]].sum() + Xe[t[-1] ^ 1]

            def greedy(u0):
                tour, left = [u0], set(range(n))
                left.discard(u0 // 2)
                while left:
                    cand = [2 * k + e for k in left for e in (0, 1)]
                    tour.append(min(cand, key=lambda v: C[tour[-1] ^ 1, v]))
                    left.discard(tour[-1] // 2)
                return tour

            def improve(tour):
                while True:
                    improved = True
                    while improved:                                  # 2-opt
                        improved = False
                        for i in range(n):
                            for j in range(i, n):
                                old = ((C[tour[i - 1] ^ 1, tour[i]] if i > 0 else X[tour[i]])
                                       + (C[tour[j] ^ 1, tour[j + 1]] if j < n - 1 else Xe[tour[j] ^ 1]))
                                new = ((C[tour[i - 1] ^ 1, tour[j] ^ 1] if i > 0 else X[tour[j] ^ 1])
                                       + (C[tour[i], tour[j + 1]] if j < n - 1 else Xe[tour[i]]))
                                if new < old - 1e-9:
                                    tour[i:j + 1] = [u ^ 1 for u in tour[i:j + 1][::-1]]
                                    improved = True
                    best_t, best_c = tour, total(tour)               # or-opt: 把连着的 1-3 笔挪到别处(可以倒过来走)
                    for size in (1, 2, 3):
                        for j in range(n - size + 1):
                            seg, rest = tour[j:j + size], tour[:j] + tour[j + size:]
                            for piece in (seg, [u ^ 1 for u in seg[::-1]]):
                                for p in range(len(rest) + 1):
                                    cand = rest[:p] + piece + rest[p:]
                                    c_ = total(cand)
                                    if c_ < best_c - 1e-9:
                                        best_t, best_c = cand, c_
                    if best_t is tour:
                        return tour
                    tour = best_t

            best = None                                              # 从进来最便宜的几个端点各排一次, 取总代价最小的
            for u0 in np.argsort(X)[:min(AUTO_STARTS, 2 * n)]:
                t = improve(greedy(int(u0)))
                if best is None or total(t) < best[0]:
                    best = (total(t), t)
            return best[1]

        if not any(closed for _, closed in pieces):                  # 全是开放笔画: 按 order_open 的顺序走
            out = []
            for u in order_open():
                k, e = divmod(u, 2)
                R = pieces[k][0] if e == 0 else pieces[k][0][::-1]
                if not out:                                          # 第一笔: 顺着笔画方向从基板边直线进来
                    t_in = unit(R[1] - R[0])
                    lam = float(to_plate(R[:1], -t_in[None, :])[0])
                    out = [_densify(np.array([R[0] - lam * t_in, R[0]]), 1.0), R[1:]]
                    entry = LineString([R[0] - lam * t_in, R[0]])
                else:
                    src = int(tree.query(cur)[1])
                    pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)[1]
                    out += [connector(cur, R[0], pred, src), R[1:]]
                cur, before = R[-1].copy(), R[-2].copy()
        else:
            # ---- 入口: 顺着切线从基板边直线进来
            best = None
            for k in range(len(pieces)):
                idx, t = ends(k)
                p = pieces[k][0][idx]
                lam = to_plate(p, -t)
                cost = lam + AUTO_CROSS * crossing(p - lam[:, None] * t, p)
                j = int(np.argmin(cost))
                if best is None or cost[j] < best[0]:
                    best = (float(cost[j]), k, int(idx[j]), t[j], float(lam[j]))
            _, first, e, t_in, lam = best
            R, closed = pieces[first]
            if closed:
                R = np.roll(R, -e, axis=0)
                if np.dot(R[1] - R[0], t_in) < 0:                           # 顺着进来的方向绕这一圈
                    R = np.vstack((R[:1], R[:0:-1]))
            elif e != 0:
                R = R[::-1]
            part, cur, before = walk(R, closed)
            out = [_densify(np.array([R[0] - lam * t_in, R[0]]), 1.0), part]
            entry = LineString([R[0] - lam * t_in, R[0]])
            todo = [k for k in range(len(pieces)) if k != first]

            # ---- 中间各段
            while todo:
                src = int(tree.query(cur)[1])
                dist, pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
                go = cur - before
                best = None
                for k in todo:
                    R, closed = pieces[k]
                    if closed:
                        dk = dist[tree.query(R)[1]]
                        i = int(np.argmin(dk))
                        val = dk[i] if np.isfinite(dk[i]) else 1e6 + float(np.hypot(*(R[i] - cur)))
                        cand = [(val, k, i)]
                    else:                                                    # 开放笔画: 两头都试, 连上去不要折返
                        cand = []
                        for end, into in ((0, R[min(1, len(R) - 1)] - R[0]), (len(R) - 1, R[max(len(R) - 2, 0)] - R[-1])):
                            dk = dist[int(tree.query(R[end])[1])]
                            link = R[end] - cur
                            turns = (angle(go, link) + angle(link, into)) if np.hypot(*link) > 1e-9 else angle(go, into)
                            val = (dk if np.isfinite(dk) else 1e6 + float(np.hypot(*link))) + AUTO_TURN * turns
                            cand.append((val, k, end))
                    for c_ in cand:
                        if best is None or c_[0] < best[0]:
                            best = c_
                _, k, i = best
                R, closed = pieces[k]
                if closed:                                                   # 在最近点前后挑连接点: 斜着过去, 离开和进入都不急转
                    t_n, pick = tangents(R, True), None
                    for half in (8, 16):
                        for j in (np.arange(-half, half + 1) + i) % len(R):
                            link = R[j] - cur
                            if np.hypot(*link) < 1e-9 or not fat.contains(LineString([cur, R[j]])):
                                continue
                            a_out = angle(go, link)
                            if a_out > np.radians(100.0):
                                continue
                            c_ = np.hypot(*link) + AUTO_TURN * (a_out + min(angle(link, t_n[j]), angle(link, -t_n[j])))
                            if pick is None or c_ < pick[0]:
                                pick = (c_, int(j))
                        if pick is not None:
                            break
                    if pick is not None:
                        i = pick[1]
                    R = np.roll(R, -i, axis=0)
                elif i != 0:
                    R = R[::-1]
                conn = connector(cur, R[0], pred, src)
                if closed:
                    come = R[0] - (conn[-2] if len(conn) >= 2 else (cur if len(conn) == 1 else before))
                    if np.dot(come, R[1] - R[0]) < 0:
                        R = np.vstack((R[:1], R[:0:-1]))
                part, cur, before = walk(R, closed)
                out += [conn, part]
                todo.remove(k)

        # ---- 出口: 顺着切线直线出去; 在目标附近和进来的直线挨着(一个喷斑半径以内)的部分也算作经过目标
        src = int(tree.query(cur)[1])
        dist, pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
        go, best = cur - before, None
        beside_in = entry.buffer(self.R0).intersection(foot.buffer(self.R0))
        for k in range(len(pieces)):
            idx, t = ends(k, leave=True)
            q = pieces[k][0][idx]
            reach = dist[tree.query(q)[1]]
            lam = to_plate(q, t)
            link = q - cur
            near = np.hypot(*link.T) < 1e-9
            turns = np.where(near, angles(go[None, :], t), angles(go[None, :], link) + angles(link, t))
            line = shapely.linestrings(np.stack((q, q + lam[:, None] * t), axis=1))
            cost = (np.where(np.isfinite(reach), reach, 1e6 + np.hypot(*link.T)) + lam + AUTO_TURN * turns
                    + AUTO_CROSS * (crossing(q, q + lam[:, None] * t) + shapely.length(shapely.intersection(line, beside_in))))
            j = int(np.argmin(cost))
            if best is None or cost[j] < best[0]:
                best = (float(cost[j]), q[j].copy(), t[j], float(lam[j]))
        _, q, t_out, lam = best
        out += [connector(cur, q, pred, src), _densify(np.array([q, q + lam * t_out]), 1.0)[1:]]
        P = np.vstack([pc for pc in out if len(pc)])
        P = P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 0.05]]
        return _smooth_open(P, AUTO_SMOOTH) if AUTO_SMOOTH > 0 else P

    def _principal_angle(self, foot):
        """目标轮廓最小外接矩形长边的方向(弧度)。"""
        c = np.asarray(foot.minimum_rotated_rectangle.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[2] - c[1]
        e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
        return float(np.arctan2(e[1], e[0]))

    def _pass_lines(self, foot, theta):
        """
        沿方向 theta 的平行笔画: 线间距 track_step, 最外两条离轮廓半个间距; 每条线和目标轮廓相交的每一段是一笔,
        两头各缩进半个间距(掉头留在轮廓里面)。带洞的形状, 一条线会被洞切成几笔。
        """
        from shapely.geometry import LineString
        s = self.track_step
        u, nrm = np.array([np.cos(theta), np.sin(theta)]), np.array([-np.sin(theta), np.cos(theta)])
        pts = np.vstack([np.asarray(p.exterior.coords) for p in getattr(foot, "geoms", [foot]) if p.geom_type == "Polygon"])
        pn, pu = pts @ nrm, pts @ u
        half, mid = 0.5 * (pu.max() - pu.min()) + 10.0, 0.5 * (pu.max() + pu.min())
        offs = list(np.arange(pn.min() + 0.5 * s, pn.max() - 0.5 * s + 1e-9, s))
        if not offs or (pn.max() - 0.5 * s) - offs[-1] > 0.4 * s:
            offs.append(pn.max() - 0.5 * s)
        out = []
        for o in offs:
            seg = foot.intersection(LineString([o * nrm + (mid - half) * u, o * nrm + (mid + half) * u]))
            for part in getattr(seg, "geoms", [seg]):
                if part.geom_type != "LineString" or part.length < s + 2.0:
                    continue
                a, b = np.asarray(part.coords)[0], np.asarray(part.coords)[-1]
                v = (b - a) / np.hypot(*(b - a))
                out.append(_densify(np.array([a + 0.5 * s * v, b - 0.5 * s * v]), 1.0))
        return out

    def _route_basis(self, S, sim, P):
        """K: (求解网格点数, 路线段数), 每列 = 喷嘴沿这一段匀速走、共停留 1 s 在平基板上留下的高度。"""
        cx, cy, g = S["cx"], S["cy"], self.solve_grid
        m = int(np.ceil(self.R0 / g)) + 2
        frac = ((np.arange(4) + 0.5) / 4.0)[:, None]
        rows, cols, vals = [], [], []
        for i in range(len(P) - 1):
            sub, mid = P[i] + (P[i + 1] - P[i]) * frac, 0.5 * (P[i] + P[i + 1])
            ix, iy = int(round((mid[0] - cx[0]) / g)), int(round((mid[1] - cy[0]) / g))
            i0, i1, j0, j1 = max(ix - m, 0), min(ix + m + 1, cx.size), max(iy - m, 0), min(iy + m + 1, cy.size)
            if i0 >= i1 or j0 >= j1:
                continue
            acc = sum(sim.flat((cx[i0:i1] - q[0])[None, :] ** 2 + (cy[j0:j1] - q[1])[:, None] ** 2) for q in sub) / (4 * STEP_TIME_S)
            jj, ii = np.nonzero(acc > 0)
            rows.append((jj + j0) * cx.size + ii + i0); cols.append(np.full(jj.size, i)); vals.append(acc[jj, ii])
        shape = (cx.size * cy.size, len(P) - 1)
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape).tocsc()

    def _route_points(self, s):
        """
        路线 -> 1 ms 一个点的轨迹 (N,3): x, y, 层号(0)。喷涂点沿穿过各节点的三次样条走(不是节点之间的折线: 折线在节点处
        是尖角, 1 ms 轨迹上的瞬时加速度会远超上限; 样条的曲率和求走速时按节点算的曲率半径一致)。每段内匀加速, 每个 1 ms
        时刻走到的弧长按解析式算。进出基板时基板外的那一小段同 _beyond_edge。同时返回到达每个节点的时刻。
        """
        from scipy.interpolate import CubicSpline
        P, v, L, a = s["nodes"], np.sqrt(s["w"]), s["seglen"], self.a_max * 1000.0
        Sn = np.r_[0.0, np.cumsum(L)]
        va, vb = v[:-1], v[1:]
        rest = va + vb <= 0                                          # 从静止到静止: 前一半加速, 后一半减速
        acc = np.where(rest, 0.0, (vb * vb - va * va) / (2.0 * L))
        with np.errstate(divide="ignore", invalid="ignore"):
            dur = np.where(rest, 2.0 * np.sqrt(L / a),
                           np.where(np.abs(acc) < 1e-9, L / np.maximum(va, 1e-12), (vb - va) / np.where(acc == 0, 1.0, acc)))
        pre, t_pre = np.zeros((0, 2)), 0.0
        if v[0] > 0:                                                 # _beyond_edge 的点在越过边缘前 0.5, 1.5, ... ms
            d = self._beyond_edge(v[0])[::-1]
            pre, t_pre = P[0] - d[:, None] * (P[1] - P[0]) / L[0], STEP_TIME_S * d.size
        starts = t_pre + np.r_[0.0, np.cumsum(dur)[:-1]]
        node_t = np.r_[starts, starts[-1] + dur[-1]]
        marks = np.arange(t_pre + 0.5 * STEP_TIME_S, node_t[-1], STEP_TIME_S)
        seg = np.clip(np.searchsorted(starts, marks, side="right") - 1, 0, len(L) - 1)
        tau = np.minimum(marks - starts[seg], dur[seg])
        half = 0.5 * dur[seg]
        run = np.where(rest[seg], np.where(tau <= half, 0.5 * a * tau ** 2, L[seg] - 0.5 * a * (dur[seg] - tau) ** 2),
                       va[seg] * tau + 0.5 * acc[seg] * tau ** 2)
        u0, u1 = (P[1] - P[0]) / L[0], (P[-1] - P[-2]) / L[-1]        # 两端沿第一段/最后一段的方向, 和基板外的直线接上
        xy = CubicSpline(Sn, P, axis=0, bc_type=((1, u0), (1, u1)))(Sn[seg] + np.clip(run, 0.0, L[seg]))
        post = np.zeros((0, 2))
        if v[-1] > 0:                                                # 越过边缘后: 接着 1 ms 一个点, 以 a_max 减速
            tau = marks[-1] + STEP_TIME_S * np.arange(1, int(np.ceil(2.0 * self.R0 / v[-1] / STEP_TIME_S)) + 2) - node_t[-1]
            if np.isfinite(a):
                tau = tau[tau < v[-1] / a]
            d = v[-1] * tau - (0.5 * a * tau ** 2 if np.isfinite(a) else 0.0)
            post = P[-1] + d[d < self.R0, None] * u1
        out = np.vstack((pre, xy, post))
        return np.column_stack((out, np.zeros(len(out)))), node_t

    def _best_route(self, S, sim):
        """
        几种自动路线都试: 一圈圈往里缩; 沿目标主轴(最小外接矩形的长边)的平行笔画; 垂直于主轴的平行笔画。
        每种先做 AUTO_SCREEN 轮"解走速 -> 仿真 -> 修正目标", 挑仿真误差最小的那种(和它相差不到 AUTO_SCREEN_TIE 的也算),
        在它的基础上做完剩下的修正。
        (第一轮用的是平基板上的沉积, 坡面上普遍偏薄, 只看第一轮分不出好坏, 所以至少做两轮再挑。)
        """
        foot = self._footprint(S)
        theta = self._principal_angle(foot)
        jobs = []
        for kind, th in (("rings", None), ("lines", theta), ("lines", theta + np.pi / 2)):
            try:
                jobs.append(self._route_job(S, sim, foot, kind, th))
            except ValueError:
                continue
        if not jobs:
            raise ValueError("目标太小或太窄: 生成不出路线")
        first = min(self.refine + 1, AUTO_SCREEN)
        for job in jobs:
            self._route_iterate(S, sim, job, first)
        lead = min(j["best"]["rmse"] for j in jobs)
        finals = [j for j in jobs if j["best"]["rmse"] <= lead * (1.0 + AUTO_SCREEN_TIE)]   # 差不多好的都做完
        for job in finals:
            self._route_iterate(S, sim, job, self.refine + 1 - first)
        best = min(finals, key=lambda j: j["best"]["rmse"])["best"]
        best["screen"] = {j["label"]: j["best"]["rmse"] for j in jobs if j not in finals}
        best["finals"] = {j["label"]: j["best"]["rmse"] for j in finals}
        return best

    def _plan_route(self, S, sim, kind="rings", theta=None):
        """只用一种自动路线规划(kind="rings" 或 "lines", theta = 笔画方向, 弧度), 做完 refine 轮修正。"""
        job = self._route_job(S, sim, self._footprint(S), kind, theta)
        self._route_iterate(S, sim, job, self.refine + 1)
        return job["best"]

    def _route_job(self, S, sim, foot, kind, theta):
        """
        根据目标形状自动生成路线, 适用于任意形状:
          目标轮廓(_footprint) -> 一段段路径: kind="rings" 逐层内缩的一圈圈(_rings), kind="lines" 沿 theta 方向的
          平行笔画(_pass_lines) -> 串成一条在目标内部走的连续路线(_route) -> 弯道限速(v^2 <= AUTO_AN a r;
          弯道上切向加速度 <= AUTO_AT a)。走速由 _route_iterate 求解。
        """
        if kind == "rings":
            pieces = [(r, True) for r in self._rings(foot)]
        else:
            pieces = [(p, False) for p in self._pass_lines(foot, theta)]
        if not pieces:
            raise ValueError("目标太小或太窄: 轮廓往里缩半个轨道间距就没了")
        P = self._route(S, foot, pieces)
        seglen = np.hypot(*np.diff(P, axis=0).T)
        r, a = _radii(P), self.a_max * 1000.0
        stroke = dict(layer=0, track=0, y=float(P[0, 1]), i0=0, i1=len(seglen), forward=True, zero_lo=False, zero_hi=False,
                      nodes=P, seglen=seglen, radius=r, w_cap=np.minimum(self.v_top ** 2, AUTO_AN * a * r),
                      a_t=np.where(np.minimum(r[:-1], r[1:]) < AUTO_CURVED_R, AUTO_AT * a, a))
        mids = 0.5 * (P[:-1] + P[1:])
        line = RegularGridInterpolator((S["cy"], S["cx"]), S["T"], bounds_error=False, fill_value=0.0)(mids[:, ::-1])[None, :]
        return dict(kind=kind, theta=theta, label=kind if theta is None else f"{kind}@{np.degrees(theta) % 180:.0f}",
                    pieces=len(pieces), foot=foot, stroke=stroke, K=self._route_basis(S, sim, P), line=line,
                    S2=dict(S, edges=np.arange(len(seglen) + 1.0)), T_eff=S["T"].copy(), warm=None, best=None, history=[],
                    step=1.0)

    def _route_iterate(self, S, sim, job, n):
        """
        对一条路线做 n 轮: 和 "path" 相同的走速优化(_path_solve) -> 仿真执行 -> 用误差修正目标(T_eff += T - h)。
        保留误差最小的一轮; 某一轮比最好的那轮差(修正过头), 就回到最好的那轮, 修正量减半再试。
        """
        T, k, stroke = S["T"], S["k"], job["stroke"]
        for _ in range(n):
            self._path_solve(job["S2"], job["K"], [stroke], job["T_eff"], np.zeros(T.size), job["line"], job["warm"],
                             iters=40, robust=True)
            job["warm"] = {(0, 0, e): v for e, v in enumerate(stroke["w"])}
            pts, node_t = self._route_points(stroke)
            h, z, A = self._simulate(sim, pts)
            err = self._err(S, h)
            job["history"].append(err)
            if job["best"] is None or err < job["best"]["rmse"]:
                job["best"] = dict(S=S, strokes=[dict(stroke)], pts=self._with_motion(pts, z, A), h=h, rmse=err, method="route",
                                   node_t=node_t, loops=job["pieces"], foot=job["foot"], route_kind=job["kind"],
                                   route_theta=job["theta"], route_label=job["label"])
                job["base"], job["resid"] = job["T_eff"], T - h[::k, ::k]
            else:
                job["step"] *= 0.5
            job["T_eff"] = np.clip(job["base"] + job["step"] * job["resid"], 0.0, None)
        job["best"]["history"] = list(job["history"])

    # ---------------------------------------------------------------- 轨迹
    def strokes(self, S, U):
        """U[轨道] = u[层, 段]。返回按执行顺序排列的笔画: dict(layer, track, y, i0, i1, forward, dwell)。"""
        out, layers = [], max(u.shape[0] for u in U)
        for k in range(layers):
            order = range(len(U)) if k % 2 == 0 else range(len(U) - 1, -1, -1)
            for n_done, j in enumerate(order):
                if U[j].shape[0] <= k:
                    continue
                on = U[j][k] > 0
                starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
                ends = np.flatnonzero(on & ~np.r_[on[1:], False]) + 1
                # 全程出粉: 喷嘴不能空着横穿基板, 所以每一遍都从上一遍结束的那一侧出发
                forward = n_done % 2 == 0 if self.gated else len(out) % 2 == 0
                runs = list(zip(starts, ends))
                for i0, i1 in (runs if forward else runs[::-1]):
                    out.append(dict(layer=k, track=j, y=float(S["tracks"][j]), i0=int(i0), i1=int(i1),
                                    forward=forward, dwell=U[j][k, i0:i1].copy()))
        return out

    def points(self, S, strokes):
        """笔画 -> 1 ms 一个点的轨迹 (N,3): x, y, 层号。"""
        pts = []
        for s in strokes:
            edges, dwell = S["edges"][s["i0"]:s["i1"] + 1], s["dwell"]
            if not s["forward"]:
                edges, dwell = edges[::-1], dwell[::-1]
            cum = np.r_[0.0, np.cumsum(dwell)]
            marks = np.arange(0.5 * STEP_TIME_S, cum[-1], STEP_TIME_S)
            x = np.interp(marks, cum, edges)
            if not self.gated:                                       # 进出基板的那一小段也在出粉
                step = 1.0 if s["forward"] else -1.0
                x = np.r_[edges[0] - step * self._beyond_edge(self.seg / dwell[0])[::-1], x,
                          edges[-1] + step * self._beyond_edge(self.seg / dwell[-1])]
            pts.append(np.column_stack((x, np.full(x.size, s["y"]), np.full(x.size, s["layer"]))))
        return np.vstack(pts) if pts else np.zeros((0, 3))

    def _beyond_edge(self, v):
        """
        喷嘴以走速 v 越过基板边缘后(或进入前)在基板外的位置: 到边缘的距离, 1 ms 一个点, 只取离边缘不到一个喷斑半径的那些
        (更远处喷斑已经完全落在基板外)。基板外喷嘴以 a_max 减速到停(进入时是反过来的加速)。
        """
        a = self.a_max * 1000.0
        t = np.arange(0.5 * STEP_TIME_S, self.R0 / v * 2.0 + STEP_TIME_S, STEP_TIME_S)
        if np.isfinite(a):
            t = t[t < v / a]
            d = v * t - 0.5 * a * t ** 2
        else:
            d = v * t
        return d[d < self.R0]

    def core_trajectory(self, pts):
        """主仿真用的三维轨迹格式 (6,N): x, y, z, rx, ry, rz。"""
        traj = np.zeros((6, len(pts)))
        rise = pts[:, 3] if pts.shape[1] > 3 else 0.0                 # 第 4 列 = 喷嘴抬高量
        if pts.shape[1] >= 7:                                         # 第 5-7 列 = 喷流方向: 喷嘴在喷斑中心沿 -方向一个喷距处
            A = pts[:, 4:7]
            traj[0], traj[1] = pts[:, 0] - self.standoff * A[:, 0], pts[:, 1] - self.standoff * A[:, 1]
            traj[2] = self.plate_z + rise - self.standoff * A[:, 2]
            traj[3] = np.degrees(np.arcsin(np.clip(A[:, 1], -1.0, 1.0)))   # 绕 x 转(主仿真的欧拉角 ZYX, 单位 deg)
            traj[4] = np.degrees(np.arctan2(-A[:, 0], -A[:, 2]))          # 绕 y 转
        else:
            traj[0], traj[1] = pts[:, 0], pts[:, 1]
            traj[2] = self.plate_z + self.standoff + rise
        return traj

    # ---------------------------------------------------------------- 规划
    def plan(self, target_fn):
        """规划一个目标。tilt="auto" 时喷嘴竖直和喷头跟随法向各规划一次, 取仿真误差小的(两者的误差记在 candidates)。"""
        if self.tilt_mode != "auto":
            self.tilt = self.tilt_mode is True
            return self._plan_once(target_fn)
        plans = []
        for tilt in (False, True):
            self.tilt = tilt
            plans.append(self._plan_once(target_fn))
        best = min(plans, key=lambda p: p["rmse"])
        best["candidates"] = {f"{m}/{p['nozzle']}": v for p in plans for m, v in p["candidates"].items()}
        best["screened"] = {f"{m}/{p['nozzle']}": v for p in plans for m, v in p.get("screened", {}).items()}
        self.tilt = best["nozzle"] == "follow"
        return best

    def make_sim(self, S):
        """按 backend 建快速沉积模型(numpy 的 Sim3D 或 torch 的 Sim3DTorch)。"""
        kw = dict(follow=self.follow, angle_table=self.angle_table, tilt_max=TILT_MAX if self.tilt else 0.0)
        use_torch = self.backend == "torch"
        if self.backend == "auto" and self.angle_table is not None:
            try:
                import cs_sim3d_torch
                use_torch = cs_sim3d_torch.available()
            except ImportError:
                use_torch = False
        if use_torch and self.angle_table is not None:
            import cs_sim3d_torch
            return cs_sim3d_torch.Sim3DTorch(self.p, S["fx"], S["fy"], batch=self.batch, **kw)
        return Sim3D(self.p, S["fx"], S["fy"], **kw)

    def _plan_once(self, target_fn):
        S = self._setup(target_fn)
        sim = self.make_sim(S)
        nt, ns = S["tracks"].size, S["edges"].size - 1
        T, k = S["T"], S["k"]
        if self.mode == "auto":                                      # 运动规划: 一条轨迹
            best = self._plan_motion(S, sim)
            best["nozzle"] = "follow" if self.tilt else "vertical"
            best.update(self.metrics(best))
            return best
        if self.mode in ("path", "routes"):
            cands = []
            if self.mode == "path" or self.raster_in_auto:
                cands.append(self._plan_path(S, sim, self._basis(S, sim).tocsc()))
            if self.mode == "routes":                                # 几种自动路线里挑最好的
                cands.append(self._best_route(S, sim))
            best = min(cands, key=lambda c: c["rmse"])
            best["candidates"] = {}
            for c in cands:                                          # 做完全部修正的方案
                best["candidates"].update(c.get("finals", {c.get("route_label", c["method"]): c["rmse"]}))
            best["screened"] = {lab: v for c in cands for lab, v in c.get("screen", {}).items()}   # 只做了 AUTO_SCREEN 轮的
            best["nozzle"] = "follow" if self.tilt else "vertical"
            best.update(self.metrics(best))
            return best
        K = self._basis(S, sim)
        best, T_eff, state = None, T.copy(), None
        for _ in range(self.refine + 1):
            if self.gated:
                t = self._dose(K, T_eff, nt, ns)
                U = [self._layers(t[j]) for j in range(nt)]
            else:
                state = self._passes(K, T_eff, nt, ns, state)
                U = [np.tile(state["profile"][j] * self.t_lo, (state["n"][j], 1)) for j in range(nt)]
                t = np.array([u.sum(axis=0) for u in U])
            if not any(u.size for u in U):
                raise ValueError("目标太薄: 用最快的走速走一遍也比它厚, 规划结果是一遍都不喷")
            strokes = self.strokes(S, U)
            pts = self.points(S, strokes)
            h, z, A = self._simulate(sim, pts)
            pts = self._with_motion(pts, z, A)
            err = self._err(S, h)
            if best is None or err < best["rmse"]:
                best = dict(S=S, t=t, U=U, strokes=strokes, pts=pts, h=h, rmse=err, method=self.mode,
                            nozzle="follow" if self.tilt else "vertical", candidates={self.mode: err})
            T_eff = np.clip(T_eff + (T - h[::k, ::k]), 0.0, None)
        best.update(self.metrics(best))
        return best

    def ramps(self, stroke):
        """一笔之外需要的助跑距离和刹车距离 mm: 从静止以 a_max 加速到起始走速 / 从结束走速刹停。不限制加速度时为 0。"""
        if "w" in stroke:                                            # 连续路径: 只有进出基板的那两端需要助跑/刹车
            v = np.sqrt(stroke["w"])
            v = np.r_[0.0 if stroke.get("fix_lo") is not None else v[0], 0.0 if stroke.get("fix_hi") is not None else v[-1]]
        else:
            v = self.seg / stroke["dwell"]
        v_in, v_out = (v[0], v[-1]) if stroke["forward"] else (v[-1], v[0])
        return v_in ** 2 / (2 * self.a_max * 1000.0), v_out ** 2 / (2 * self.a_max * 1000.0)

    def _tip_metrics(self, plan):
        """喷嘴端点(机械臂末端)的真实加速度: 直接对 1 ms 轨迹里的喷嘴位置做二阶差分, m/s2。gated 方案笔画之间是跳过去的, 不算。"""
        if plan.get("method") == "gated" or len(plan["pts"]) < 5:
            return dict(tip_accel_max=float("nan"), tip_accel_p99=float("nan"))
        tcp = self.core_trajectory(plan["pts"])[:3].T
        a = np.linalg.norm(np.diff(tcp, 2, axis=0), axis=1) / STEP_TIME_S ** 2 / 1000.0
        return dict(tip_accel_max=float(a.max()), tip_accel_p99=float(np.percentile(a, 99)))

    def _motion_metrics(self, plan):
        """运动规划的统计: 都直接从 1 ms 轨迹算。"""
        S, pts = plan["S"], plan["pts"]
        T, h = S["T"], plan["h"][::S["k"], ::S["k"]]
        p = pts[:, :2]
        v = np.hypot(*np.diff(p, axis=0).T) / STEP_TIME_S
        a = np.hypot(*np.diff(p, 2, axis=0).T) / STEP_TIME_S ** 2 / 1000.0
        slow = v < 5.0
        cell = self.grid ** 2
        length = float(np.sum(v) * STEP_TIME_S)
        out = dict(max_err=float(np.abs(h - T).max()), height=float(T.max()), layers=1, n_strokes=1,
                   stroke_min=length, stroke_median=length, v_used=(float(v.min()), float(v.max())), v_median=float(np.median(v)),
                   accel_max=float(a.max()), accel_p95=float(np.percentile(a, 95)), ramp_max=0.0, ramp_time=0.0,
                   outside=float(plan["h"][S["T_fine"] <= 0.02 * S["T_fine"].max()].sum() / plan["h"].sum()),
                   tracks_used=1, spray_time=float(len(pts) * STEP_TIME_S), stops=int(np.sum(slow[1:] & ~slow[:-1])),
                   **self._z_metrics(plan), off_window=float(np.mean((v < self.v_min) | (v > self.v_max))),
                   v_cruise=float(np.percentile(v, 5)),
                   volume_target=float(S["T_fine"].sum() * cell), volume_sim=float(plan["h"].sum() * cell))
        out.update(self._tip_metrics(plan))
        return out

    def metrics(self, plan):
        if plan.get("method") == "motion":
            return self._motion_metrics(plan)
        S, T, h = plan["S"], plan["S"]["T"], plan["h"][::plan["S"]["k"], ::plan["S"]["k"]]
        speeds, accel, lengths, ramp_len, ramp_time = [], [], [], [0.0], 0.0
        off_window = plan.get("move_time", 0.0)                       # 换轨道的移动都很慢, 全算在实验走速范围之外
        for s in plan["strokes"]:
            L = np.asarray(s.get("seglen", self.seg))
            v = L / s["dwell"]
            off_window += float(s["dwell"][(v < self.v_min - 1e-6) | (v > self.v_max + 1e-6)].sum())
            speeds.append(v)
            lengths.append(float(np.sum(np.broadcast_to(L, v.shape))))
            if "w" in s:
                accel.append(np.abs(np.diff(s["w"])) / (2 * L))
                if "radius" in s:                                    # 弯道上的法向加速度 v^2 / r
                    accel.append(s["w"] / s["radius"])
            elif v.size > 1:
                accel.append(np.abs(np.diff(v ** 2)) / (2 * self.seg))
            ramp_len += list(self.ramps(s))
            ramp_time += sum(np.sqrt(2.0 * d / (self.a_max * 1000.0)) for d in self.ramps(s))   # 基板外/笔画外的加速和刹停
        speeds = np.concatenate(speeds)
        dwells = np.concatenate([s["dwell"] for s in plan["strokes"]])
        order = np.argsort(speeds)
        cum = np.cumsum(dwells[order])
        v_median = float(speeds[order][min(np.searchsorted(cum, 0.5 * cum[-1]), speeds.size - 1)])   # 按喷涂时间加权的中位数
        accel = np.concatenate(accel) if accel else np.zeros(1)
        cell = self.grid ** 2
        outside = plan["h"][S["T_fine"] <= 0.02 * S["T_fine"].max()].sum() / plan["h"].sum()   # 落在目标范围外的材料比例
        out = dict(max_err=float(np.abs(h - T).max()), height=float(T.max()),
                    layers=max(u.shape[0] for u in plan["U"]) if "U" in plan else 1, n_strokes=len(plan["strokes"]),
                    stroke_min=float(min(lengths)), stroke_median=float(np.median(lengths)),
                    v_used=(float(speeds.min()), float(speeds.max())), v_median=v_median,
                    accel_max=float(accel.max()) / 1000.0, accel_p95=float(np.percentile(accel, 95)) / 1000.0,   # m/s2
                    ramp_max=float(max(ramp_len)), ramp_time=float(ramp_time), outside=float(outside),
                    tracks_used=len({s["track"] for s in plan["strokes"]}),
                    spray_time=float(sum(s["dwell"].sum() for s in plan["strokes"])) + plan.get("move_time", 0.0),
                    stops=sum(int(s.get("zero_lo", False)) + int(s.get("zero_hi", False))
                              + (int((s["w"][1:-1] < 25.0).sum()) if "seglen" in s else 0) for s in plan["strokes"]),
                    **self._z_metrics(plan),
                    off_window=float(off_window / (sum(s["dwell"].sum() for s in plan["strokes"]) + plan.get("move_time", 0.0))),
                    v_cruise=float(min((np.sqrt(s["w"][3:-3]).min() for s in plan["strokes"] if "w" in s and s["w"].size > 6),
                                       default=speeds.min())),
                    volume_target=float(S["T_fine"].sum() * cell), volume_sim=float(plan["h"].sum() * cell))
        out.update(self._tip_metrics(plan))
        return out

    def _extra_motion(self, rise, axis):
        """喷嘴端点相对路径点多出来的运动: (0, 0, 抬高量) - 喷距 * 喷流方向。"""
        if axis is None:
            return np.column_stack((np.zeros_like(rise), np.zeros_like(rise), rise))
        return np.column_stack((-self.standoff * axis[:, 0], -self.standoff * axis[:, 1], rise - self.standoff * axis[:, 2]))

    def _smooth_motion(self, rise, axis=None, path_acc=None):
        """
        喷嘴抬高曲线(和喷头方向): 涂层高度、表面法向在喷嘴下方变化太快时机械臂跟不上, 做 21 ms 滑动平均。
        path_acc=None: 整条曲线反复平滑, 直到它们给喷嘴端点带来的加速度不超过 a_extra。
        path_acc 给定(每个 1 ms 点路径的加速度, mm/s2, (N,3)): 只在 |路径加速度 + 抬高/转头的加速度| 超过 0.98 a_total
        的地方(前后各 25 ms)平滑, 反复做到整条轨迹都不超, 即喷嘴端点的真实加速度不超过上限。
        方向取平均后再归一化, 倾斜角不会超过原来的上限。
        """
        z = np.asarray(rise, dtype=float).copy()
        A = None if axis is None else np.asarray(axis, dtype=float).copy()
        kernel = np.ones(21) / 21.0
        smooth = lambda v: np.convolve(np.pad(v, 10, mode="edge"), kernel, mode="valid")
        local = path_acc is not None
        a = (0.98 * self.a_total if local else 0.95 * self.a_extra) * 1000.0
        for it in range(1500 if local else 150):
            if len(z) < 3:
                break
            acc = np.diff(self._extra_motion(z, A), 2, axis=0) / STEP_TIME_S ** 2
            bad = np.linalg.norm(acc + path_acc[1:-1] if local else acc, axis=1) > a
            if not bad.any():
                break
            w = np.ones(len(z))
            if local and it < 400:                                   # 超限处前后 25 ms 全平滑, 再往外 50 ms 内逐渐过渡到不动;
                                                                     # 400 次还不行就整条平滑(路径本身不超, 一定收敛)
                hard = (np.convolve(np.pad(bad, 1).astype(float), np.ones(51), mode="same") > 0).astype(float)
                w = np.clip(np.convolve(hard, np.ones(101) / 51.0, mode="same"), 0.0, 1.0)
            z = z + w * (smooth(z) - z)
            if A is not None:
                As = A + w[:, None] * (np.column_stack([smooth(A[:, i]) for i in range(3)]) - A)
                A = As / np.linalg.norm(As, axis=1, keepdims=True)
        return z, A

    def _simulate(self, sim, pts, path_acc=None):
        """
        用快速模型执行一条 1 ms 轨迹, 返回 (高度图, 每个点喷嘴的抬高量 mm, 喷流方向)。
        喷嘴随涂层抬高时: 先让喷嘴跟着涂层走一遍得到抬高曲线(和喷头方向), 平滑到加速度不超限(_smooth_motion;
        给了 path_acc 就按喷嘴端点的总加速度), 再按平滑后的高度和方向执行。
        """
        sim.reset()
        sim.run(pts[:, :2])
        if not self.follow and not self.tilt:
            return sim.h.copy(), np.zeros(len(pts)), None
        z, A = self._smooth_motion(sim.rise, sim.axis if self.tilt else None, path_acc)
        sim.reset()
        sim.run(pts[:, :2], rise=z, axis=A)
        return sim.h.copy(), z, A

    @staticmethod
    def _with_motion(pts, z, A):
        """轨迹点 (N,3) 加上喷嘴抬高量和喷流方向: (N,4) 或 (N,7)。"""
        return np.column_stack((pts[:, :3], z)) if A is None else np.column_stack((pts[:, :3], z, A))

    def _z_metrics(self, plan):
        """喷嘴随涂层抬高、转喷头: 最大抬高量 mm, 最大倾斜角 deg, 它们给喷嘴端点带来的最大加速度 m/s2。"""
        pts = plan["pts"]
        if pts.shape[1] < 4 or len(pts) < 50:
            return dict(z_rise_max=0.0, z_accel_max=0.0, tilt_max=0.0, extra_accel_max=0.0)
        A = pts[:, 4:7] if pts.shape[1] >= 7 else None
        E = self._extra_motion(pts[:, 3], A)
        extra = np.linalg.norm(np.diff(E, 2, axis=0), axis=1) / STEP_TIME_S ** 2 / 1000.0
        acc = np.abs(np.diff(pts[:, 3], 2)) / STEP_TIME_S ** 2 / 1000.0
        tilt = float(np.degrees(np.arccos(np.clip(-A[:, 2], -1.0, 1.0))).max()) if A is not None else 0.0
        return dict(z_rise_max=float(pts[:, 3].max()), z_accel_max=float(acc.max()), tilt_max=tilt, extra_accel_max=float(extra.max()))

    # ---------------------------------------------------------------- 核对
    def single_track(self, speed, length=30.0):
        """快速模型里一条匀速直线轨道的稳态截面: 峰高, 半高宽, 截面积。"""
        g = self.grid
        sim = Sim3D(self.p, np.arange(0, length + 20 + g / 2, g), np.arange(0, 20 + g / 2, g), angle_table=self.angle_table)
        xs = np.arange(10.0, 10.0 + length, speed * STEP_TIME_S)
        sim.run(np.column_stack((xs, np.full(xs.size, 10.0))))
        prof = sim.h[:, np.argmin(np.abs(sim.x - (10 + length / 2)))]
        half = sim.y[prof > prof.max() / 2]
        return float(prof.max()), float(half.max() - half.min()), float(prof.sum() * g)

    def run_core(self, pts, x_axis_range, y_axis_range, grid):
        """把轨迹交给主仿真 simulationCore_3d.simulation_start_3d(原样调用)。返回 (x 轴, y 轴, 沉积高度图, 每点耗时)。"""
        import simulationCore_3d
        simulationCore_3d.ic.disable()
        p = cs_process.params_3d(self.feed_rpm)
        p.geometry_name = "plane"
        p.bound[0], p.bound[1], p.bound[3], p.bound[4] = x_axis_range[0], x_axis_range[1], y_axis_range[0], y_axis_range[1]
        p.bound[2] = p.bound[5] = grid
        geo = creat_geometry.substrat_geometry(p)
        if not np.isclose(float(np.max(geo.m_mesh)), self.plate_z):
            raise ValueError("plane 几何的上表面高度和基板不一致")
        s = simulationCore_3d.simulation_3d(p, types.SimpleNamespace(trajectory=self.core_trajectory(pts)), geo)
        t0 = time.time()
        with np.errstate(all="ignore"):
            s.simulation_start_3d()
        return s.x_mesh[0], s.y_mesh[:, 0], s.m_mesh - s.m_origin, (time.time() - t0) / max(len(pts), 1)


# -------------------------------------------------------------------- 示例
def _bear_relief(plate, H=2.0, w=5.0, g=0.1):
    """
    直立的熊(柏林熊的姿势: 朝左、两只前掌抬起、一条后腿迈出)的浮雕, 放在基板中心, 约 44 x 76 mm。
    轮廓由椭圆、圆和粗线段拼成(四肢都不窄于 8 mm, 比这细的细节喷斑做不出来); 高 H, 离轮廓 w mm 以内按 smoothstep 过渡
    (最陡约 32°)。第一次调用时在 g mm 的网格上算一次高度(到轮廓的距离用距离变换), 之后插值。
    """
    import shapely
    from scipy.ndimage import distance_transform_edt
    from shapely import affinity
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    x0, x1, y0, y1 = plate
    cache = {}

    def ellipse(cx, cy, a, b, deg=0.0):
        return affinity.rotate(affinity.scale(Point(cx, cy).buffer(1.0, 64), a, b), deg, origin=(cx, cy))

    def limb(points, r):
        return LineString(points).buffer(r, 32)

    def build():
        parts = [ellipse(2, -1, 14, 19, 15), ellipse(7, 11, 9, 7.5, 20),                 # 身体(前倾)、肩峰
                 limb([(-1, 13), (-7, 21)], 8), Point(-8, 24).buffer(9.5, 64),            # 脖子、头
                 ellipse(-18.5, 22.5, 6.5, 4.8, -8),                                     # 嘴
                 Point(-3.5, 33.0).buffer(3.4, 32), Point(-12.0, 32.5).buffer(3.0, 32),   # 两只耳朵
                 limb([(-3, 10), (-19, 8)], 4.2), Point(-20, 8).buffer(4.8, 32),          # 抬起的上前掌
                 limb([(-1, 1), (-16, -7)], 4.2), Point(-17, -7.5).buffer(4.8, 32),       # 下前掌
                 limb([(-3, -13), (-9, -25), (-10, -33)], 5.5), ellipse(-14, -35.5, 6.5, 3.6),   # 迈出的后腿和脚
                 limb([(8, -13), (11, -25), (12, -33)], 5.5), ellipse(9.5, -35.5, 6.5, 3.6),     # 另一条后腿和脚
                 Point(15.5, -10).buffer(3.2, 32)]                                        # 尾巴
        outline = affinity.translate(unary_union(parts).buffer(1.5).buffer(-1.5), 0.5 * (x0 + x1), 0.5 * (y0 + y1))
        gx, gy = np.arange(x0, x1 + g / 2, g), np.arange(y0, y1 + g / 2, g)
        t = np.clip(distance_transform_edt(shapely.contains_xy(outline, *np.meshgrid(gx, gy))) * g / w, 0.0, 1.0)
        return RegularGridInterpolator((gy, gx), H * (3 * t ** 2 - 2 * t ** 3), bounds_error=False, fill_value=0.0)

    def relief(X, Y):
        if "grid" not in cache:
            cache["grid"] = build()
        return cache["grid"](np.stack((Y, X), axis=-1))
    return relief


def demo_targets(planner):
    x0, x1, y0, y1 = planner.plate
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)                       # 放在基板中心

    def dome(X, Y):
        return 3.0 * np.sqrt(np.clip(1 - ((X - xc) / 15) ** 2 - ((Y - yc) / 10) ** 2, 0, None))

    def wedge(X, Y):
        ramp = np.interp(X - xc, [-15, 10, 15], [0.0, 2.5, 0.0], left=0, right=0)
        return ramp * np.clip((8 - np.abs(Y - yc)) / 3.0, 0, 1)

    def two_bumps(X, Y):
        return (2.5 * np.exp(-(((X - xc + 7) / 5.5) ** 2 + ((Y - yc) / 6.5) ** 2))
                + 1.5 * np.exp(-(((X - xc - 8) / 4.5) ** 2 + ((Y - yc - 3) / 4.5) ** 2)))

    def tian(X, Y, L=40.0, W=6.0, H=1.0):                           # 田字: 外框 40 mm, 笔画宽 6 mm, 等高 1 mm
        c = (L - W) / 2.0
        near = lambda d: np.min(np.abs(d[..., None] - np.array([-c, 0.0, c])), axis=-1) <= W / 2
        dx, dy = X - xc, Y - yc
        return H * ((np.abs(dx) <= L / 2) & (np.abs(dy) <= L / 2) & (near(dx) | near(dy)))

    def frustum_45(X, Y):                                            # 四面都是 45° 坡的台: 顶 30 x 4 mm, 高 4 mm, 底 38 x 12 mm
        return np.clip(np.minimum(4.0, np.minimum(6.0 - np.abs(Y - yc), 19.0 - np.abs(X - xc))), 0.0, None)

    def ridge(height):                                               # 沿 x 贯穿基板的长条, 截面是 16 mm 宽的抛物线
        return lambda X, Y: height(X) * np.clip(1 - ((Y - yc) / 8) ** 2, 0, None)

    return {"ridge_taper_110x16": ridge(lambda X: np.interp(X, [x0, x1], [1.0, 2.0])),                  # 高度从 1 渐变到 2 mm
            "ridge_wave_110x16": ridge(lambda X: 1.5 + 0.5 * np.sin(2 * np.pi * (X - x0) / (x1 - x0))),  # 高度 1-2 mm 起伏一个周期
            "dome_30x20x3": dome, "wedge_30x16x2.5": wedge, "two_bumps": two_bumps, "tian_40x6x1": tian,
            "frustum_45x4": frustum_45, "berlin_bear": _bear_relief(planner.plate)}


def default_demos(planner):
    """直接运行脚本时规划哪几个示例。passes: 两个贯穿基板的长条 + 一个局部形状(用来看它做不准)。"""
    if planner.mode == "passes":
        return ["ridge_taper_110x16", "ridge_wave_110x16", "dome_30x20x3"]
    if planner.mode in ("auto", "routes"):
        return ["dome_30x20x3", "wedge_30x16x2.5", "two_bumps", "tian_40x6x1", "frustum_45x4"]
    return ["dome_30x20x3", "wedge_30x16x2.5", "two_bumps"]


def mode_tag(planner):
    """输出文件名里区分走法的后缀: 默认的 auto 不带后缀。"""
    return _mode_tag(planner) + ("" if planner.feed_rpm is None else f"_feed{planner.feed_rpm:g}")


def _mode_tag(planner):
    if planner.mode == "auto":
        return {True: "", False: "_vertical", "auto": "_bothnozzles"}[planner.tilt_mode]
    tilt = {True: "_tilt", False: "_vertical" if planner.mode == "routes" else "", "auto": ""}[planner.tilt_mode]
    if planner.mode == "routes":
        return "_routes" + tilt + ("_withraster" if planner.raster_in_auto else "")
    if planner.mode == "path":
        return ("_path" if planner.turn == "stop" else "_path_loop") + tilt
    return f"_{planner.mode}" + tilt


# -------------------------------------------------------------------- STL 目标
def _top_surface(tri, gx, gy):
    """三角形网格的顶面: H[y, x] = 盖住该点的三角形里最高的 z, 没有三角形盖住的地方是 -inf。tri: (n, 3, 3)。"""
    H = np.full((gy.size, gx.size), -np.inf)
    for (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) in tri:
        den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if abs(den) < 1e-12:                                         # 竖直面: 俯视没有面积
            continue
        i0, i1 = np.searchsorted(gx, min(x1, x2, x3) - 1e-9), np.searchsorted(gx, max(x1, x2, x3) + 1e-9)
        j0, j1 = np.searchsorted(gy, min(y1, y2, y3) - 1e-9), np.searchsorted(gy, max(y1, y2, y3) + 1e-9)
        if i0 == i1 or j0 == j1:
            continue
        X, Y = gx[None, i0:i1], gy[j0:j1, None]
        a = ((y2 - y3) * (X - x3) + (x3 - x2) * (Y - y3)) / den      # 重心坐标
        b = ((y3 - y1) * (X - x3) + (x1 - x3) * (Y - y3)) / den
        c = 1.0 - a - b
        z = np.where((a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9), a * z1 + b * z2 + c * z3, -np.inf)
        np.maximum(H[j0:j1, i0:i1], z, out=H[j0:j1, i0:i1])
    return H


def target_from_stl(planner, path, at=None, base_z=None, rotate=(0.0, 0.0, 0.0), size=None, height=None):
    """
    STL 文件 -> (目标函数, 信息 dict)。目标函数直接交给 planner.plan()。

    约定: STL 单位 mm, z 轴垂直基板朝上(和项目里 stl_file/Substratplate.stl 一致)。
    目标高度 = STL 顶面的 z - base_z。规划器只认"每个 (x, y) 一个高度", 所以悬垂、空腔和不贴基板的底面
    都会被当成实心; 这种情况下高度图的体积会比 STL 实体大, 信息里的 overfill 会给出多出的比例。

    base_z : STL 坐标里基板上表面的 z。None = STL 的最低点, 即整个 STL 都是要喷出来的材料。
    at     : (x, y), 把 STL 的 xy 包围盒中心放到基板上的这个位置。
             None = STL 的 xy 范围本来就在基板内则保持原位, 否则放到基板中心。
    rotate : (rx, ry, rz) deg, 先绕包围盒中心依次绕 x、y、z 轴转(例如把立着的模型放倒, 让正面朝上做成浮雕)。
    size   : 转完后等比缩放, 让 xy 两边里大的那边 = size mm。None = 不缩放。
    height : 转完、缩放完后只压缩 z, 让目标最高 = height mm(做成浮雕)。None = 不压缩。
    转、缩放、压缩之后再按上面的规则定位置和高度。
    """
    import trimesh                                                   # 只有读 STL 才需要
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import binary_erosion

    mesh = trimesh.load_mesh(path)
    tri = np.array(mesh.triangles, dtype=float)
    transformed = any(rotate) or size is not None or height is not None
    if any(rotate):
        c = 0.5 * (tri.reshape(-1, 3).min(axis=0) + tri.reshape(-1, 3).max(axis=0))
        rx, ry, rz = np.radians(rotate)
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        tri = (tri - c) @ (Rz @ Ry @ Rx).T + c
    if size is not None:
        ext = tri.reshape(-1, 3).max(axis=0) - tri.reshape(-1, 3).min(axis=0)
        tri = tri * (float(size) / max(ext[0], ext[1]))
    if height is not None:
        z = tri[..., 2]
        b = z.min() if base_z is None else float(base_z)
        tri[..., 2] = b + (z - b) * float(height) / (z.max() - b)
    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    x0, x1, y0, y1 = planner.plate
    mid = 0.5 * (lo[:2] + hi[:2])
    if at is not None:
        shift, placed = np.asarray(at, dtype=float) - mid, f"包围盒中心放在指定的 ({at[0]:g}, {at[1]:g})"
    elif lo[0] >= x0 and hi[0] <= x1 and lo[1] >= y0 and hi[1] <= y1:
        shift, placed = np.zeros(2), "STL 的 xy 已在基板范围内, 保持原位"
    else:
        shift, placed = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)]) - mid, "STL 的 xy 不在基板范围内, 已把包围盒中心移到基板中心"
    tri[..., 0] += shift[0]
    tri[..., 1] += shift[1]
    box = (lo[0] + shift[0], hi[0] + shift[0], lo[1] + shift[1], hi[1] + shift[1])
    if box[0] < x0 - 1e-6 or box[1] > x1 + 1e-6 or box[2] < y0 - 1e-6 or box[3] > y1 + 1e-6:
        raise ValueError(f"STL 放不进基板: 它占 x {box[0]:.1f}..{box[1]:.1f}, y {box[2]:.1f}..{box[3]:.1f} mm, "
                         f"基板是 x {x0:g}..{x1:g}, y {y0:g}..{y1:g} mm")

    g = planner.grid                                                 # 高度图取在仿真网格上, 四周多留一圈 0
    gx = x0 + g * np.arange(int(np.floor((box[0] - x0) / g)) - 1, int(np.ceil((box[1] - x0) / g)) + 2)
    gy = y0 + g * np.arange(int(np.floor((box[2] - y0) / g)) - 1, int(np.ceil((box[3] - y0) / g)) + 2)
    top = _top_surface(tri, gx, gy)
    covered = np.isfinite(top)
    base = float(lo[2] if base_z is None else base_z)
    h = np.clip(np.where(covered, top - base, 0.0), 0.0, None)
    if h.max() <= 0:
        raise ValueError(f"STL 在 z = {base:g} 以上没有材料 (STL 的 z 范围 {lo[2]:g}..{hi[2]:g})")
    interp = RegularGridInterpolator((gy, gx), h, bounds_error=False, fill_value=0.0)

    info = dict(faces=len(tri), size=tuple(hi - lo), placed=placed, box=box, base_z=base, z_range=(float(lo[2]), float(hi[2])),
                height=float(h.max()), volume_map=float(h.sum() * g * g), volume_stl=None, overfill=None)
    if mesh.is_watertight and base <= lo[2] + 1e-9 and not transformed:   # 整个实体都在基板以上、没变形时, 两个体积才可比
        edge = covered & ~binary_erosion(covered)
        raster = float(edge.sum() * g * g * h.max())                 # 轮廓上一圈网格点带来的体积误差上限
        extra = info["volume_map"] - float(mesh.volume)
        info["volume_stl"] = float(mesh.volume)
        info["overfill"] = float(extra / mesh.volume) if extra > raster else 0.0
    return (lambda X, Y: interp(np.stack([Y, X], axis=-1))), info


def add_arguments(ap):
    ap.add_argument("--mode", choices=("auto", "routes", "path", "passes", "gated"), default="auto",
                    help="auto = 运动规划, 一次优化出整条喷嘴轨迹(默认); routes = 对比用, 几种由形状生成的路线都算、取好的; "
                         "path = 沿 x 来回扫描的连续路径; "
                         "passes = 每一遍横穿基板; gated = 假设能停粉(对比)。后三种的输出文件名带后缀")
    ap.add_argument("--with-raster", action="store_true",
                    help="routes 模式下也把沿 x 来回扫描(path)当作候选一起比较; 输出文件名带 _withraster")
    ap.add_argument("--feed", type=float, help="送粉率 1/min; 不给 = Parameter_3d.ini 里的值。输出文件名带 _feed<值>")
    ap.add_argument("--backend", choices=("auto", "numpy", "torch"), default="auto",
                    help="快速沉积模型: torch = 每 --batch 个 1 ms 点一起在 GPU 上算; numpy = 一步一步算; auto(默认) = 有 GPU 就用 torch")
    ap.add_argument("--batch", type=int, default=16, help="torch 版一批算多少个 1 ms 点(默认 16)")
    ap.add_argument("--fixed-height", action="store_true", help="喷嘴高度固定在基板上方一个喷距处(默认随涂层抬高)")
    ap.add_argument("--no-angle", action="store_true", help="不按入射角给沉积打折, 和主仿真一样只乘余弦(对比用)")
    ap.add_argument("--tilt", action="store_true", help=f"只用喷头跟随表面法向(最大倾斜 {TILT_MAX:g}°); 输出文件名带 _tilt")
    ap.add_argument("--vertical", action="store_true", help="用竖直喷嘴(auto 默认喷头跟随法向, routes 默认两种都试); 输出文件名带 _vertical")
    ap.add_argument("--v-slow", type=float, help="只用于 path 且 --turn stop: 巡航走速的下限 mm/s; 不给 = 不设下限, 只喷一层")
    ap.add_argument("--turn", choices=("stop", "loop"), default="stop",
                    help="只用于 path: stop = 在目标边上停下再换轨道(默认); loop = 在目标外转半圆弯、不停下。loop 的输出文件名带 _loop")
    ap.add_argument("--track-step", type=float,
                    help="轨道间距 mm; 不给 = 连续路径用 2 mm(使用者定的), passes / gated 用实验步距的中位数 1 mm。间距越大, 掉头越少")
    ap.add_argument("--stl", help="目标形状的 STL 文件 (单位 mm, z 朝上)")
    ap.add_argument("--at", nargs=2, type=float, metavar=("X", "Y"), help="把 STL 的 xy 包围盒中心放到基板上的这个位置 mm")
    ap.add_argument("--base-z", type=float, help="STL 坐标里基板上表面的 z; 默认 = STL 的最低点")
    ap.add_argument("--rot-x", type=float, default=0.0, help="STL 先绕 x 轴转这么多度(例如 -90: 把立着的模型放倒、正面朝上)")
    ap.add_argument("--rot-y", type=float, default=0.0, help="STL 绕 y 轴转这么多度(在 --rot-x 之后)")
    ap.add_argument("--rot-z", type=float, default=0.0, help="STL 绕 z 轴转这么多度(在 --rot-y 之后)")
    ap.add_argument("--size", type=float, help="转完后等比缩放, 让 xy 两边里大的那边等于这么多 mm")
    ap.add_argument("--height", type=float, help="只压缩高度, 让目标最高等于这么多 mm(把模型做成浮雕)")
    ap.add_argument("--name", help="输出文件名里用的目标名; 默认 = STL 文件名")


def stl_target_from_args(planner, args):
    """命令行的 --stl ... -> (目标名, 目标函数), 并打印读到了什么。"""
    path = _os.path.join(START_DIR, args.stl)
    name = (args.name or _os.path.splitext(_os.path.basename(path))[0]).replace(" ", "_")
    fn, i = target_from_stl(planner, path, at=args.at, base_z=args.base_z, rotate=(args.rot_x, args.rot_y, args.rot_z),
                            size=args.size, height=args.height)
    how = ", ".join(t for t in (f"转 ({args.rot_x:g}, {args.rot_y:g}, {args.rot_z:g})°" if any((args.rot_x, args.rot_y, args.rot_z)) else "",
                                f"缩放到 {args.size:g} mm" if args.size else "", f"高度压到 {args.height:g} mm" if args.height else "") if t)
    print(f"STL {_os.path.basename(path)}: {i['faces']} 个三角形, " + (f"{how}后" if how else "")
          + f"尺寸 {i['size'][0]:.1f} x {i['size'][1]:.1f} x {i['size'][2]:.1f} mm")
    print(f"  位置: {i['placed']}; 在基板上占 x {i['box'][0]:.1f}..{i['box'][1]:.1f}, y {i['box'][2]:.1f}..{i['box'][3]:.1f} mm")
    print(f"  高度: 以 STL 的 z = {i['base_z']:g} 为基板上表面, 目标最高 {i['height']:.2f} mm"
          + (f"; 喷嘴随涂层抬高, 始终离涂层 {planner.standoff:g} mm" if planner.follow else
             f"; 喷嘴高度不变, 喷到最高处时离涂层 {planner.standoff - i['height']:.1f} mm (起始 {planner.standoff:g} mm)"))
    if i["volume_stl"] is None:
        print(f"  体积: 高度图 {i['volume_map']:.0f} mm3 (STL 不封闭或用了 --base-z, 无法和 STL 实体体积比较)")
    else:
        print(f"  体积: 高度图 {i['volume_map']:.0f} mm3, STL 实体 {i['volume_stl']:.0f} mm3")
        if i["overfill"] > 0:
            print(f"  注意: 高度图比 STL 实体多 {i['overfill'] * 100:.0f}%。STL 有悬垂、空腔或不贴基板的底面, 这些地方被当成了实心")
    return name, fn


def save(planner, name, plan):
    """轨迹(主仿真格式, 含喷嘴高度) + 方案表 + 高度图。自动路线存 _route.csv(每个节点的 x, y, 喷嘴 z, 走速),
    其余走法存 _strokes.csv(每一笔一行)。同名的另一种表如果是旧的, 一并删掉, 免得混淆。"""
    S = plan["S"]
    np.save(_os.path.join(OUT, f"plan3d_{name}_traj.npy"), planner.core_trajectory(plan["pts"]))
    route_csv, strokes_csv = _os.path.join(OUT, f"plan3d_{name}_route.csv"), _os.path.join(OUT, f"plan3d_{name}_strokes.csv")
    if plan.get("method") in ("route", "motion"):
        s = plan["strokes"][0]
        P, v = s["nodes"], np.sqrt(s["w"])
        t_pts = (np.arange(len(plan["pts"])) + 0.5) * STEP_TIME_S
        traj = planner.core_trajectory(plan["pts"])                   # 喷嘴位置和姿态, 取到每个路线节点的时刻
        at = lambda row: np.interp(plan["node_t"], t_pts, row)
        z = at(traj[2])
        cols = [plan["node_t"], P[:, 0], P[:, 1], at(traj[0]), at(traj[1]), z, at(traj[3]), at(traj[4]), v]
        np.savetxt(route_csv, np.column_stack(cols), delimiter=",", fmt=["%.4f"] + ["%.3f"] * 8,
                   header="t_s,x_mm,y_mm,nozzle_x_mm,nozzle_y_mm,nozzle_z_mm,rot_x_deg,rot_y_deg,v_mm_s", comments="")
        np.savez_compressed(_os.path.join(OUT, f"plan3d_{name}.npz"), route_xy=P, route_z=z, route_v=v,
                            x=S["fx"], y=S["fy"], height=plan["h"].astype(np.float32), target=S["T_fine"].astype(np.float32))
        if _os.path.exists(strokes_csv):
            _os.remove(strokes_csv)
        return
    if _os.path.exists(route_csv):
        _os.remove(route_csv)
    rows = []
    for n, s in enumerate(plan["strokes"]):
        v = planner.seg / s["dwell"]
        xa, xb = S["edges"][s["i0"]], S["edges"][s["i1"]]
        v_in, v_out = (v[0], v[-1]) if s["forward"] else (v[-1], v[0])
        rows.append((n, s["layer"] + 1, s["y"], xa if s["forward"] else xb, xb if s["forward"] else xa,
                     v.mean(), v.min(), v.max(), s["dwell"].sum(), v_in, v_out, *planner.ramps(s)))
    np.savetxt(_os.path.join(OUT, f"plan3d_{name}_strokes.csv"), np.array(rows), delimiter=",",
               fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.1f", "%.1f", "%.1f", "%.4f", "%.1f", "%.1f", "%.1f", "%.1f"],
               header="stroke,layer,y_mm,x_start_mm,x_end_mm,v_mean_mm_s,v_min_mm_s,v_max_mm_s,duration_s,"
                      "v_start_mm_s,v_end_mm_s,lead_in_mm,lead_out_mm", comments="")
    np.savez_compressed(_os.path.join(OUT, f"plan3d_{name}.npz"), tracks_y=S["tracks"], seg_edges_x=S["edges"],
                        dwell_s=np.array([np.pad(u, ((0, plan["layers"] - u.shape[0]), (0, 0))) for u in plan["U"]]),
                        x=S["fx"], y=S["fy"], height=plan["h"].astype(np.float32), target=S["T_fine"].astype(np.float32))


def figure(planner, plans, file_name="plan3d_demo"):
    fig, axes = plt.subplots(len(plans), 5, figsize=(22, 3.9 * len(plans)), squeeze=False)
    for r, (name, plan) in enumerate(plans.items()):
        S, h, T = plan["S"], plan["h"], plan["S"]["T_fine"]
        ext = [S["fx"][0], S["fx"][-1], S["fy"][0], S["fy"][-1]]
        band = S.get("band", (ext[2], ext[3]))                       # 只画目标附近(自动路线仿真的是整块基板)
        vmax = max(T.max(), h.max())
        for ax, img, title in ((axes[r, 0], T, f"{name}: target / mm"), (axes[r, 1], h, "simulated plan / mm")):
            im = ax.imshow(img, origin="lower", extent=ext, vmin=0, vmax=vmax, cmap="viridis", aspect="equal")
            ax.set_title(title); fig.colorbar(im, ax=ax, shrink=0.8)
        e = np.abs(h - T).max()
        im = axes[r, 2].imshow(h - T, origin="lower", extent=ext, vmin=-e, vmax=e, cmap="RdBu_r", aspect="equal")
        axes[r, 2].set_title(f"error / mm  (rmse {plan['rmse']:.3f}, max {plan['max_err']:.2f})")
        fig.colorbar(im, ax=axes[r, 2], shrink=0.8)
        for ax in (axes[r, 0], axes[r, 1], axes[r, 2]):
            ax.set_ylim(*band)
        jy, ix = summit(T)
        ax = axes[r, 3]
        ax.plot(S["fx"], T[jy], "k--", lw=1.1, label="target, along x")
        ax.plot(S["fx"], h[jy], "tab:red", lw=1.2, label="plan, along x")
        ax.plot(S["fy"] - S["fy"][jy] + S["fx"][ix], T[:, ix], "--", color="0.5", lw=1.1, label="target, along y (shifted)")
        ax.plot(S["fy"] - S["fy"][jy] + S["fx"][ix], h[:, ix], "tab:blue", lw=1.2, label="plan, along y (shifted)")
        ax.set_xlim(S["fx"][0], S["fx"][-1])
        ax.set_title("sections through the highest point"); ax.set_xlabel("mm"); ax.set_ylabel("height / mm")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        box = [S["edges"][0], S["edges"][-1], S["tracks"][0] - planner.track_step / 2, S["tracks"][-1] + planner.track_step / 2]
        kind = plan.get("method", planner.mode)
        if kind in ("route", "motion"):
            from matplotlib.collections import LineCollection
            st = plan["strokes"][0]
            P, v = st["nodes"], np.sqrt(st["w"])
            im = LineCollection(np.stack((P[:-1], P[1:]), axis=1), cmap="magma", norm=plt.Normalize(0, planner.v_min))
            im.set_array(0.5 * (v[:-1] + v[1:]))
            im.set_linewidth(0.9)
            axes[r, 4].add_collection(im)
            axes[r, 4].contour(S["fx"], S["fy"], T, levels=[0.02 * T.max()], colors="0.6", linewidths=0.6)
            axes[r, 4].set_aspect("equal")
            kind_txt = {"rings": f"{plan['loops']} loops"}.get(plan.get("route_kind"),
                                                                  f"{plan['loops']} passes, {np.degrees(plan.get('route_theta') or 0.0) % 180:.0f} deg")
            if kind == "motion":
                axes[r, 4].set_title(f"trajectory, mm/s (tip <= {plan['tip_accel_max']:.2f} m/s2)", fontsize=10)
            else:
                axes[r, 4].set_title(f"route ({kind_txt}), mm/s", fontsize=10)
        elif kind == "gated":
            nlay = np.array([(u > 0).sum(axis=0) if u.shape[0] else np.zeros(S["edges"].size - 1) for u in plan["U"]])
            im = axes[r, 4].imshow(nlay, origin="lower", cmap="magma", aspect="equal", extent=box)
            axes[r, 4].set_title(f"passes per segment ({plan['layers']} layers, {plan['n_strokes']} strokes)")
        elif kind == "raster":
            first = np.array([u[0] if u.shape[0] else np.zeros(S["edges"].size - 1) for u in plan["U"]])
            speed = np.where(first > 0, planner.seg / np.maximum(first, 1e-12), np.nan)
            im = axes[r, 4].imshow(speed, origin="lower", cmap="magma", aspect="equal", extent=box, vmin=0, vmax=planner.v_min)
            axes[r, 4].plot(plan["pts"][::3, 0], plan["pts"][::3, 1], color="c", lw=0.4, alpha=0.7)
            axes[r, 4].set_title(f"path, speed mm/s ({plan['n_strokes'] - 1} turns, {plan['stops']} stops)")
        else:
            speed = np.array([planner.seg / u[0] if u.shape[0] else np.full(S["edges"].size - 1, np.nan) for u in plan["U"]])
            count = [u.shape[0] for u in plan["U"] if u.shape[0]]
            im = axes[r, 4].imshow(speed, origin="lower", cmap="magma", aspect="equal", extent=box, vmin=planner.v_min, vmax=planner.v_max)
            axes[r, 4].set_title(f"speed mm/s ({plan['n_strokes']} passes, {min(count)}-{max(count)} per track)")
        if kind in ("route", "motion"):                              # 只画目标附近, 看得清路线; 进出的直线画到图边为止
            jj, ii = np.nonzero(T > 0.02 * T.max())
            axes[r, 4].set_xlim(max(ext[0], S["fx"][ii.min()] - 12.0), min(ext[1], S["fx"][ii.max()] + 12.0))
            axes[r, 4].set_ylim(max(ext[2], S["fy"][jj.min()] - 12.0), min(ext[3], S["fy"][jj.max()] + 12.0))
        else:
            axes[r, 4].set_xlim(ext[0], ext[1]); axes[r, 4].set_ylim(*band)
        fig.colorbar(im, ax=axes[r, 4], shrink=0.8)
        for ax in (axes[r, 0], axes[r, 1], axes[r, 2], axes[r, 4]):
            ax.set_xlabel("x / mm"); ax.set_ylabel("y / mm")
    fig.tight_layout()
    out = _os.path.join(OUT, f"{file_name}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def check_against_core(planner):
    """小目标: 同一条轨迹分别给快速模型和三维主仿真, 在同一网格上比较。主仿真里没有按入射角辨识的沉积比例,
    所以这里的快速模型也不用它(只乘余弦), 比的是两边共有的部分。"""
    x0, x1, y0, y1 = planner.plate
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    plan = planner.plan(lambda X, Y: 1.0 * np.clip(1 - ((X - xc) / 7) ** 2 - ((Y - yc) / 5) ** 2, 0, None))
    S, pts = plan["S"], plan["pts"]
    yr = S.get("band", (S["fy"][0], S["fy"][-1]))
    if planner.gated:
        print(f"小目标(14x10 mm 抛物面, 高 1 mm): {len(pts)} 个轨迹点, {plan['layers']} 层")
    else:                                                            # 整个方案对主仿真来说太长: 只取开头一段
        near = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= yr[0]) & (pts[:, 1] <= yr[1])
        pts = pts[near][:700]                                        # 主仿真会忽略基板外的点, 这里两边都不算; 只比目标附近
        pad = np.ceil(planner.R0 + 2.0)                              # 网格盖住每个点的整个喷斑(只在基板边上截断)
        yr = (max(y0, pts[:, 1].min() - pad), min(y1, pts[:, 1].max() + pad))
        print(f"小目标(14x10 mm 抛物面, 高 1 mm)的方案开头 {len(pts)} 个轨迹点")
    for grid in (0.25, 0.2):
        xa, ya, dep, dt = planner.run_core(pts, (S["fx"][0], S["fx"][-1]), yr, grid)
        fast = Sim3D(planner.p, xa, ya, tilt_max=TILT_MAX if planner.tilt else 0.0)
        fast.run(pts[:, :2], rise=pts[:, 3] if pts.shape[1] > 3 else None,     # 喷嘴高度和方向和交给主仿真的一样
                 axis=pts[:, 4:7] if pts.shape[1] >= 7 else None)
        bad = ~np.isfinite(dep)
        d = np.where(bad, np.nan, dep)
        print(f"  网格 {grid} mm: 主仿真每点 {dt * 1e3:.0f} ms, NaN 网格点 {int(bad.sum())}/{dep.size}; "
              f"主仿真最高 {np.nanmax(d):.3f} mm, 快速模型最高 {fast.h.max():.3f} mm; "
              f"两者 rmse {rmse(d, fast.h):.4f} mm, 最大差 {np.nanmax(np.abs(d - fast.h)):.3f} mm; "
              f"体积 主仿真 {np.nansum(d) * grid ** 2:.1f} / 快速 {fast.h.sum() * grid ** 2:.1f} mm3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="三维直接规划。不带 --stl 时规划自带的示例目标。")
    ap.add_argument("names", nargs="*", help="只规划这几个自带示例(例如 berlin_bear); 不给就规划默认的几个")
    add_arguments(ap)
    ap.add_argument("--core", action="store_true", help="另外用三维主仿真核对一小段轨迹(较慢)")
    args = ap.parse_args()

    planner = Planner3D(mode=args.mode, v_slow=args.v_slow, turn=args.turn, track_step=args.track_step, feed_rpm=args.feed,
                        backend=args.backend, batch=args.batch,
                        follow=not args.fixed_height, angle=not args.no_angle,
                        tilt=True if args.tilt else (False if args.vertical else None), raster_in_auto=args.with_raster)
    tag = mode_tag(planner)
    p, exp = planner.p, cs_process.experiments()
    print(f"三维参数(Parameter_3d.ini): nozzle_r={p.nozzle_r:g} mm, displacement_angle={p.displacement_angle:g} rad, "
          f"k_2={p.modell_k_2:g}, a={p.modell_a:g}, 送粉率={p.rpm_n * 60:g}/min, volumen={p.volumen:g}")
    print(f"基板 {p.geometry_name}: x {planner.plate[0]:g}-{planner.plate[1]:g}, y {planner.plate[2]:g}-{planner.plate[3]:g} mm, "
          f"上表面 z={planner.plate_z:g}; 喷距 {planner.standoff:g} mm; 仿真网格 {planner.grid:g} mm")
    print(f"由此得到: 喷斑半径 {planner.R0:.2f} mm, 中心增高 {planner.s0 * 1e3:.2f} um/ms, 沉积体积流量 {planner.Q:.1f} mm3/s")
    print(f"工艺窗口(实验记录): 走速 {planner.v_min:g}-{planner.v_max:g} mm/s; 轨道间距 {planner.track_step:g} mm ({planner.track_step_source}); "
          f"分段 {planner.seg:g} mm")
    print(f"机械臂走速上限(使用者给定): {planner.v_top:g} mm/s, 没有下限。path 走法按它; passes / gated 走法按实验走速范围")
    if planner.angle_table is not None:
        print(f"入射角对沉积量的影响(粉末 {planner.material}, 各喷射角单独辨识的参数; 最后一点外推到 0): "
              + ", ".join(f"{g:g}° {v:.2f}" for g, v in zip(*planner.angle_table)))
    else:
        print("不按入射角打折(和主仿真一样只乘余弦)")
    if np.isfinite(planner.a_max):
        a = planner.a_max * 1000.0
        print(f"喷嘴端点加速度上限(使用者给定): {planner.a_total:g} m/s2; 路径用 {planner.a_max:g}, 喷嘴抬高和转喷头用 {planner.a_extra:g}"
              + {True: f"; 喷头跟随表面法向, 最大倾斜 {TILT_MAX:g}°", False: "; 喷嘴竖直",
                 "auto": f"; 喷嘴竖直和喷头跟随法向(最大倾斜 {TILT_MAX:g}°)都试, 取好的"}[planner.tilt_mode])
        print(f"按路径的加速度: 从静止加速到 {planner.v_top:g} mm/s 需要 {planner.v_top ** 2 / (2 * a):.1f} mm; "
              f"从静止加速到 {planner.v_min:g} / {planner.v_max:g} mm/s 需要 "
              f"{planner.v_min ** 2 / (2 * a):.1f} / {planner.v_max ** 2 / (2 * a):.1f} mm, "
              f"从 {planner.v_min:g} 加速到 {planner.v_max:g} mm/s 需要 {(planner.v_max ** 2 - planner.v_min ** 2) / (2 * a):.1f} mm")
    print()

    print("单道截面: Parameter_3d.ini 的模型 vs 实测(AP1, 喷距 30 mm, 两种送粉率)")
    rows = [r for r in cs_process._rows(cs_process.PEAK_CSV) if r["ap"] == "AP1" and float(r["nozzle_distance"]) == planner.standoff]
    print(f"  {'v mm/s':>7} | {'模型(ini 送粉率)':<28} | 实测 Cu 低/高送粉          | 实测 316L 低/高送粉")
    for v in exp["speeds"]:
        pk, w, ar = planner.single_track(v)
        cells = []
        for mat in ("cu", "fe"):
            m = sorted((float(r["peak_meas"]), float(r["width50_meas"]), float(r["area_meas"]))
                       for r in rows if r["material_fit"] == mat and float(r["velocity"]) == v)
            cells.append(" / ".join(f"{a:.3f} {b:.2f} {c:.3f}" for a, b, c in m))
        print(f"  {v:>7g} | 峰 {pk:.3f} 宽 {w:.2f} 面积 {ar:.3f}   | {cells[0]} | {cells[1]}")
    print("  (每组三个数: 峰高 mm, 半高宽 mm, 截面积 mm2)\n")

    if args.core:
        check_against_core(planner)
        print()

    if args.stl:
        name, fn = stl_target_from_args(planner, args)
        targets, fig_name = {name: fn}, f"plan3d_{name}{tag}"
        print()
    else:
        demos = demo_targets(planner)
        for name in args.names:
            if name not in demos:
                raise SystemExit(f"未知目标 {name}; 可选: {', '.join(demos)}")
        names = args.names or default_demos(planner)
        targets = {name: demos[name] for name in names}
        fig_name = f"plan3d_{'_'.join(args.names)}_overview{tag}" if args.names else f"plan3d_demo{tag}"

    print({"gated": "假设一笔之外可以停粉(短笔画方案, 只用来对比):",
           "passes": "喷枪全程出粉: 每一遍都横穿整块基板, 加减速和掉头在基板外。",
           "path": f"喷枪全程出粉: 一条连续路径, 在目标范围内来回走、在基板上掉头, 走速 0-{planner.v_top:g} mm/s。",
           "auto": f"喷枪全程出粉: 运动规划, 一次优化出整条喷嘴轨迹(路径形状和走速一起), 喷嘴端点加速度 <= {planner.a_total:g} m/s2; "
                   f"走速 0-{planner.v_top:g} mm/s。",
           "routes": f"喷枪全程出粉(对比用): 按形状生成几种路线(一圈圈往里缩 / 沿形状主轴的平行笔画 / 垂直于主轴的平行笔画), "
                     f"都算一遍取仿真误差小的; 走速 0-{planner.v_top:g} mm/s。"}[planner.mode]
          + ("  喷嘴随涂层抬高。" if planner.follow else "  喷嘴高度固定。"))
    plans = {}
    print(f"{'target':<20}{'rmse':>7}{'max err':>9}{'height':>8}{'layers':>8}{'tracks':>8}{'passes' if planner.mode == 'passes' else 'strokes':>9}"
          f"{'time s':>8}{'v used mm/s':>13}{'accel p95/max m/s2':>20}{'volume sim/target':>19}{'off target':>12}{'plan s':>8}")
    for name, fn in targets.items():
        t0 = time.time()
        plan = planner.plan(fn)
        plans[name] = plan
        save(planner, name + tag, plan)
        print(f"{name:<20}{plan['rmse']:>7.3f}{plan['max_err']:>9.2f}{plan['height']:>8.2f}{plan['layers']:>8}{plan['tracks_used']:>8}"
              f"{plan['n_strokes']:>9}{plan['spray_time']:>8.1f}"
              f"{plan['v_used'][0]:>8.0f}-{plan['v_used'][1]:.0f}{plan['accel_p95']:>14.1f}/{plan['accel_max']:.1f}"
              f"{plan['volume_sim']:>11.0f}/{plan['volume_target']:.0f}{plan['outside'] * 100:>11.0f}%{time.time() - t0:>8.1f}", flush=True)
    print("  (time s = 喷嘴在基板上的时间; off target = 落在基板上的材料里, 落到目标范围之外的比例)")
    if np.isfinite(planner.a_max) and planner.gated:
        print("\n笔画起止的加减速(在笔画之外, 假设这两段不出粉):")
        for name, plan in plans.items():
            print(f"  {name:<20}最长的助跑/刹车距离 {plan['ramp_max']:.1f} mm; 全部笔画的加减速时间合计 {plan['ramp_time']:.0f} s, "
                  f"是喷涂时间的 {plan['ramp_time'] / plan['spray_time']:.0f} 倍")
        print("  如果这两段不能停粉, 加减速时喷出的材料会是方案本身的这么多倍, 方案就不成立。")
    elif planner.mode in ("path", "auto", "routes"):
        print("\n路线和走速:")
        for name, plan in plans.items():
            tip = (f"喷嘴端点的实际加速度(1 ms 轨迹上的二阶差分): 最大 {plan['tip_accel_max']:.2f}, 99% 分位 {plan['tip_accel_p99']:.2f} m/s2 "
                   f"(上限 {planner.a_total:g})")
            if planner.mode == "auto":
                cand = ", ".join(f"{key} 模型误差 {v:.3f}" for key, v in plan["starts"].items())
                print(f"  {name:<20}一条优化出的轨迹; 起点 = {plan['loops']} 笔平行笔画(方向 {np.degrees(plan['route_theta']) % 180:.0f}°; "
                      f"候选 {cand}), " + ("喷头跟随法向" if plan["nozzle"] == "follow" else "喷嘴竖直")
                      + f"; 各轮 rmse(第 0 轮是起点): {' '.join(f'{e:.3f}' for e in plan['history'])} mm")
                print(f"  {'':<20}基板上减速到 5 mm/s 以下 {plan['stops']} 次; 走速中位数 {plan['v_median']:.0f} mm/s; "
                      f"喷嘴最多抬高 {plan['z_rise_max']:.2f} mm" + (f", 喷头最多倾斜 {plan['tilt_max']:.0f}°" if plan["nozzle"] == "follow" else ""))
                print(f"  {'':<20}{tip}")
                continue
            if planner.mode == "routes":
                def label(key):
                    words = {"rings": "一圈圈", "raster": "沿 x 来回扫描", "follow": "跟随法向", "vertical": "竖直"}
                    return " + ".join(words.get(part, f"平行笔画 {part[6:]}°" if part.startswith("lines@") else part)
                                      for part in key.split("/"))
                if plan["method"] == "route":
                    how = (f"自动路线, {plan['loops']} 圈" if plan["route_kind"] == "rings" else
                           f"自动路线, {plan['loops']} 笔平行笔画(方向 {np.degrees(plan['route_theta']) % 180:.0f}°)")
                else:
                    how = "沿 x 来回扫描"
                how += ", 喷头跟随法向" if plan["nozzle"] == "follow" else ", 喷嘴竖直"
                cand = ", ".join(f"{label(m)} {v:.3f}" for m, v in plan["candidates"].items())
                print(f"  {name:<20}选用{how}; 做完修正的方案 rmse: {cand} mm")
                if plan.get("screened"):
                    print(f"  {'':<20}只做了 {AUTO_SCREEN} 轮修正就被淘汰的: "
                          + ", ".join(f"{label(m)} {v:.3f}" for m, v in plan["screened"].items()) + " mm")
                print(f"  {'':<20}基板上减速到 5 mm/s 以下 {plan['stops']} 次; 按喷涂时间算走速中位数 {plan['v_median']:.0f} mm/s; "
                      f"喷嘴最多抬高 {plan['z_rise_max']:.2f} mm" + (f", 喷头最多倾斜 {plan['tilt_max']:.0f}°" if plan["nozzle"] == "follow" else ""))
                print(f"  {'':<20}{tip}  (这种走法只在路线节点上检查加速度, 实际会超)")
                continue
            if planner.turn == "loop":
                radii = [s["arc_r"] for s in plan["strokes"][:-1]]
                speeds = [np.sqrt(min(planner.a_max * 1000.0 * r, planner.v_top ** 2)) for r in radii]
                print(f"  {name:<20}在目标外转弯 {len(radii)} 次, 半径 {min(radii):.1f}-{max(radii):.1f} mm, "
                      f"转弯走速 {min(speeds):.0f}-{max(speeds):.0f} mm/s; 笔画比目标多走 {planner.turn_out:g} mm")
            print(f"  {name:<20}在基板上停下 {plan['stops']} 次, 换轨道的移动合计 {plan.get('move_time', 0.0):.1f} s; "
                  f"按喷涂时间算走速中位数 {plan['v_median']:.0f} mm/s; 进出基板需要 {plan['ramp_max']:.1f} mm 的助跑/刹车距离")
        for name, plan in plans.items():
            print(f"  {name:<20}喷涂时间里有 {plan['off_window'] * 100:.0f}% 的走速在实验做过的 {planner.v_min:g}-{planner.v_max:g} mm/s 之外")
        print("  沉积模型只用实验范围内的单道数据核对过(单道峰高约 0.06-0.22 mm); 范围外的沉积量是外推的。")
    elif np.isfinite(planner.a_max):
        print("\n基板外的加减速和掉头(喷出的粉不落在基板上):")
        for name, plan in plans.items():
            print(f"  {name:<20}基板两端各需要 {plan['ramp_max']:.1f} mm 的助跑/刹车距离; 基板外加减速合计 {plan['ramp_time']:.0f} s, "
                  f"基板上 {plan['spray_time']:.0f} s, 即出粉时间里有 {plan['spray_time'] / (plan['spray_time'] + plan['ramp_time']) * 100:.0f}% 在基板上")
    print(f"\n[done] 图 -> {figure(planner, plans, fig_name)}")
    print(f"       每个目标: plan3d_<name>{tag}_traj.npy(主仿真轨迹 6xN, 含喷嘴高度), "
          f"_route.csv(auto: 每 {MOTION_DT * 1000:g} ms 一行; routes: 每个路线节点一行) 或 _strokes.csv(每一笔一行), .npz(高度图等)")

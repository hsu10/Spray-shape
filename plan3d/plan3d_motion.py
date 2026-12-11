"""
运动规划: 一次求出整条喷嘴轨迹。

轨迹 = 时间上的均匀三次 B 样条, 控制点每 DT 一个; 未知量是全部控制点的位置和整条轨迹的时间尺度, 所以路径的形状、
沿途的快慢和总共喷多久一起优化。控制点的二阶差分 / dt^2 就是曲线在节点处的加速度, 节点之间是线性插值, 所以约束住
控制点就约束住了整条曲线(转弯也在里面)。约束的是喷嘴端点的真实加速度:
    |路径加速度 + 喷嘴抬高和转喷头带来的加速度| <= MARGIN * a_total,  |路径加速度| <= MARGIN * a_total
速度同理: B 样条的速度是以控制点一阶差分 / dt 为控制点的二次 B 样条, 落在这些控制点的凸包里, 所以约束
    |控制点一阶差分 + 喷嘴抬高和转喷头带来的位移| <= MARGIN * v_top * dt,  |控制点一阶差分| <= MARGIN * v_top * dt
就约束住了整条曲线上喷头(喷嘴端点)和喷涂点的速度。
目标是沉积高度和目标高度的均方误差。优化时用平基板上的线性模型(GridDeposit), 乘上增益图、加上残差场, 让它和上一次
仿真完全一致(斜面、喷头倾斜、入射角效率、沿法向生长都在仿真里)。求解: 增广拉格朗日 + L-BFGS-B。

步骤(plan_motion):
  1. 起点: 三条初始路线(plan3d_route) —— 横跨形状长轴的平行笔画、掉头最少方向的平行笔画、一圈圈沿轮廓走 ——
     各在线性模型上优化一次(不仿真, 几秒), 取模型误差最小的; 和横跨长轴的相差不到 DIR_TIE 时取横跨长轴的
     (线性模型不含斜坡效应, 而斜坡效应偏向笔画横穿斜坡)。
  2. 仿真这条轨迹, 然后 ROUNDS 轮 "按当前模型优化 -> 仿真 -> 更新模型"。保留误差最小的一轮; 某一轮变差,
     就回到最好的一轮、模型修正取平均再试。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from cs_process import STEP_TIME_S
from plan3d_deposit import TILT_MAX, GridDeposit, bspline_matrix
from plan3d_route import FOOT_LEVEL, footprint, initial_trajectory, pass_direction, principal_angle

DT = 0.01               # 轨迹的 B 样条控制点间隔 s(数值设置)
SUB = 4                 # 每个控制点间隔里取几个点算沉积(数值设置)
ROUNDS = 3              # "优化 -> 仿真 -> 更新模型" 做几轮
MARGIN = 0.97           # 优化时加速度和速度按上限的这个倍数约束, 留一点余量
DIR_TIE = 0.05          # 起点的线性模型误差和横跨长轴的相差不到这个比例时取横跨长轴的(由 6 个测试形状的结果定)
ITERS = 3000            # 增广拉格朗日每一步里 L-BFGS-B 最多迭代几次(一般几百次就收敛)
LAM = 1e-6              # 加速度平方的权重, 只为数值稳定(很小)
WALL_SLOPE = float(np.tan(np.radians(60.0)))   # 目标坡度超过它的地方算"墙"(喷斑做不出来的竖直边)
EDGE_WEIGHT_MIN = 0.2   # 加权最小二乘: 和整个目标一样高的竖直墙, 墙根、墙顶的权重(见 edge_weights)


def band_rmse(S, h, W=None):
    """仿真高度和目标的均方根误差, 在目标附近算: 沿 y 是目标外扩一个喷斑半径加余量, 沿 x 是整块基板。W: 权重(求解网格)。"""
    rows = (S["cy"] >= S["band"][0] - 1e-9) & (S["cy"] <= S["band"][1] + 1e-9)
    w = np.ones_like(S["T"][rows]) if W is None else W[rows]
    return float(np.sqrt(np.sum(w * (h[::S["k"], ::S["k"]][rows] - S["T"][rows]) ** 2) / w.sum()))


def edge_weights(S, dep, band):
    """
    加权最小二乘的权重(求解网格上)。目标里坡度超过 WALL_SLOPE 的"墙"喷斑做不出来; 离墙 band mm 以内(墙两侧)
    权重 = 1 / (1 + (r / r0)^2): r = |目标被喷斑核抹平后 - 目标|, 是喷斑本身做不到的那部分误差的估计;
    r0 取成让和整个目标一样高的竖直墙在墙根、墙顶的权重是 EDGE_WEIGHT_MIN。墙越矮降得越少, 离墙远一点 r 很快变小;
    其余地方, 以及没有墙的形状, 权重都是 1。免得优化为了追做不到的墙在墙边堆料、往墙外多喷, 把内部也带坏。
    墙在仿真网格(0.1 mm)上找: 求解网格 0.5 mm 上的中心差分把 1 mm 高的竖直台阶算成 45°, 认不出来。
    """
    from scipy.ndimage import distance_transform_edt
    T, g, k = S["T"], float(S["fx"][1] - S["fx"][0]), S["k"]
    gy, gx = np.gradient(S["T_fine"], g)
    wall = np.hypot(gx, gy) > WALL_SLOPE
    if not wall.any():
        return np.ones_like(T)
    near = (distance_transform_edt(~wall) * g <= band)[::k, ::k]
    r = np.abs(dep.conv(T) / dep.conv(np.ones_like(T)) - T)
    r0 = 0.5 * T.max() * np.sqrt(EDGE_WEIGHT_MIN / (1.0 - EDGE_WEIGHT_MIN))
    return np.where(near, 1.0 / (1.0 + (r / r0) ** 2), 1.0)


def critical_layer_height(sim, track_step, slope_deg=TILT_MAX):
    """
    推进前沿单层临界高度 mm: 按当前喷斑轮廓(sim.flat)与道距(track_step), 相邻道逐道堆叠到单位高度时,
    前沿尚未覆盖一侧的瞬态最大坡度 = s_front * H; 令它不超过 slope_deg(默认 45°, 喷头最大倾角/辨识范围上限)
    得 H_crit = tan(slope_deg) / s_front。超过这个高度还单遍硬堆, 先喷的道会把后喷的道挡成 >45° 瞬态悬崖、引发锯齿。
    """
    g = 0.1
    span = np.ceil(sim.R0 + 4.0)
    ax = np.arange(-span, span + g / 2, g)
    xx, yy = np.meshgrid(ax, ax)
    prof = sim.flat(xx * xx + yy * yy).sum(axis=1)
    y_grid = np.arange(-(span + 4.0 * track_step), span + 4.0 * track_step + g / 2, g)
    kmax = int(np.ceil((span + 4.0 * track_step) / track_step)) + 2
    front, full = np.zeros_like(y_grid), np.zeros_like(y_grid)
    for k in range(-kmax, kmax + 1):
        p = np.interp(y_grid - k * track_step, ax, prof, left=0.0, right=0.0)
        full += p
        if k <= 0:
            front += p
    s_front = float(np.abs(np.gradient(front / full[len(full) // 2], g)).max())
    return float(np.tan(np.radians(slope_deg)) / max(s_front, 1e-12))


def choose_layers(pl, S, sim):
    """按推进前沿临界高度自动定层数: 目标内 90% 分位高度超过单层临界高度时分多层错位叠加。pl.layers 给定时照用。"""
    if pl.layers is not None:
        return int(pl.layers)
    Tf = S["T_fine"]
    m = Tf > FOOT_LEVEL * float(Tf.max())
    if not m.any():
        return 1
    h90 = float(np.percentile(Tf[m], 90))
    return max(1, int(np.ceil(h90 / critical_layer_height(sim, pl.track_step))))


def plan_motion(pl, S, sim):
    """pl: 规划器(cs_plan3d.Planner3D); S: 网格和目标(Planner3D.setup); sim: 快速沉积模型。返回方案 dict。"""
    foot = footprint(S["T_fine"], S["fx"], S["fy"])
    T, k = S["T"], S["k"]
    dep = GridDeposit(sim, S["cx"], S["cy"])
    nref = float((T > 0.02 * T.max()).sum())
    W = edge_weights(S, dep, pl.R0) if pl.edge_weight else np.ones_like(T)
    layers = choose_layers(pl, S, sim)
    starts = []                                                      # 起点候选(pl.start 限定只试哪一类)
    if pl.start in ("auto", "passes"):
        th_cross, th_turn = principal_angle(foot) + np.pi / 2, pass_direction(foot, pl.track_step)
        starts.append(_start(pl, S, sim, foot, th_cross, dep, nref, W, layers))  # 横跨长轴的笔画(放第一个: 差不多好时取它)
        if abs((th_turn - th_cross + np.pi / 2) % np.pi - np.pi / 2) > np.radians(1.0):
            starts.append(_start(pl, S, sim, foot, th_turn, dep, nref, W, layers))   # 掉头最少方向的笔画
    if pl.start in ("auto", "rings"):
        starts.append(_start(pl, S, sim, foot, None, dep, nref, W, layers))  # 一圈圈沿轮廓走
    st = min(starts, key=lambda s_: s_["model_rmse"])
    if st["model_rmse"] >= starts[0]["model_rmse"] * (1.0 - DIR_TIE):
        st = starts[0]
    Q, ldt, n_ctrl, spans, dt0 = st["Q"], st["ldt"], st["n_ctrl"], st["spans"], st["dt0"]
    samples, D2, fixed = st["samples"], st["D2"], st["fixed"]

    def model_from(h, z, A, Qr, ldt_r):
        """让线性模型和这次仿真一致: 增益图 eta、残差场 delta、喷嘴抬高/转头在各节点的二阶差分 dE 和一阶差分 dE1。"""
        dt = dt0 * np.exp(ldt_r)
        H = dep.height(samples @ Qr, dt / SUB)
        eta = gain_map(h[::k, ::k], H)
        E = extra_motion(pl.standoff, z, A)
        tk = (np.arange(-1, spans + 2) * dt) / STEP_TIME_S - 0.5    # 节点时刻(前后各多一个)对应的 1 ms 序号
        Ek = np.column_stack([np.interp(tk, np.arange(len(E)), E[:, i]) for i in range(3)])
        return dict(eta=eta, delta=h[::k, ::k] - eta * H, dE=Ek[:-2] - 2.0 * Ek[1:-1] + Ek[2:], dE1=np.diff(Ek, axis=0))

    def run(Qr, ldt_r):
        pts = motion_points(Qr, n_ctrl, dt0 * np.exp(ldt_r))
        acc = np.zeros((len(pts), 3))
        acc[1:-1, :2] = np.diff(pts[:, :2], 2, axis=0) / STEP_TIME_S ** 2
        vel = np.zeros((len(pts) - 1, 3))
        vel[:, :2] = np.diff(pts[:, :2], axis=0) / STEP_TIME_S
        h, z, A = simulate(pl, sim, pts, acc, vel)
        return dict(rmse=band_rmse(S, h), score=band_rmse(S, h, W), pts=with_motion(pts, z, A), h=h, Q=Qr, ldt=ldt_r,
                    model=model_from(h, z, A, Qr, ldt_r))

    best = run(Q, ldt)
    cur, history = best["model"], [best["rmse"]]
    for _ in range(ROUNDS):
        Q, ldt = _optimize(pl, dep, samples, D2, Q, ldt, dt0, fixed, cur["eta"], T - cur["delta"], cur["dE"], nref, W,
                           dE1=cur["dE1"])
        res = run(Q, ldt)
        history.append(res["rmse"])
        if res["score"] < best["score"]:                             # 按优化的目标(加权误差)比
            best, cur = res, res["model"]
        else:                                                        # 变差了: 回到最好的一轮, 模型修正取平均
            Q, ldt = best["Q"], best["ldt"]
            cur = {key: 0.5 * (best["model"][key] + res["model"][key]) for key in ("eta", "delta", "dE", "dE1")}
    Q, dt = best["Q"], dt0 * np.exp(best["ldt"])
    vel = (Q[2:] - Q[:-2]) / (2.0 * dt)                              # 各节点的速度(B 样条的导数)
    return dict(S=S, pts=best["pts"], h=best["h"], rmse=best["rmse"], history=history, foot=foot,
                knots=bspline_matrix(n_ctrl, np.arange(spans + 1, dtype=float)) @ Q, knot_v=np.hypot(*vel.T),
                knot_t=np.arange(spans + 1) * dt, theta=st["theta"], pieces=st["pieces"], layers=layers, start=st["label"],
                starts={s_["label"]: s_["model_rmse"] for s_ in starts}, weights=W)


def _start(pl, S, sim, foot, theta, dep, nref, W, layers=1):
    """一个起点: 初始路线(theta = 笔画方向; None = 一圈圈) -> 拟合成 B 样条 -> 在线性模型上优化(不仿真)。"""
    T = S["T"]
    pts0, pieces = initial_trajectory(pl, S, sim.flat, foot, theta, W, layers=layers, v_top=MARGIN * pl.v_top)
    spans = max(4, int(round(len(pts0) * STEP_TIME_S / DT)))
    n_ctrl, dt0 = spans + 3, len(pts0) * STEP_TIME_S / spans
    fit = bspline_matrix(n_ctrl, (np.arange(len(pts0)) + 0.5) * STEP_TIME_S / dt0)
    D2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n_ctrl - 2, n_ctrl)).tocsr()
    Q = splu((fit.T @ fit + 1e-6 * (D2.T @ D2)).tocsc()).solve(np.asarray(fit.T @ pts0[:, :2]))
    samples = bspline_matrix(n_ctrl, np.repeat(np.arange(spans), SUB) + np.tile((np.arange(SUB) + 0.5) / SUB, spans))
    fixed = np.zeros(n_ctrl, dtype=bool)
    fixed[:2] = fixed[-2:] = True                                    # 起点和终点(基板外)的位置和速度不动
    Q, ldt = _optimize(pl, dep, samples, D2, Q, 0.0, dt0, fixed, np.ones_like(T), T, np.zeros((n_ctrl - 2, 3)), nref, W)
    rows = (S["cy"] >= S["band"][0] - 1e-9) & (S["cy"] <= S["band"][1] + 1e-9)
    H = dep.height(samples @ Q, dt0 * np.exp(ldt) / SUB)
    Wr = W[rows]
    pfx = "" if layers == 1 else f"{layers} 层错位 × "
    label = f"{pfx}{pieces} 圈沿轮廓" if theta is None else f"{pfx}{pieces} 笔平行笔画({np.degrees(theta) % 180:.0f}°)"
    return dict(theta=theta, pieces=pieces, layers=layers, label=label, Q=Q, ldt=ldt, n_ctrl=n_ctrl, spans=spans, dt0=dt0,
                samples=samples, D2=D2, fixed=fixed,
                model_rmse=float(np.sqrt(np.sum(Wr * (H[rows] - T[rows]) ** 2) / Wr.sum())))


def _optimize(pl, dep, samples, D2, Q, ldt, dt0, fixed, eta, target, dE, nref, W, dE1=None):
    """
    min 0.5 sum W (eta * 线性沉积(Q, dt) - target)^2 / nref(W: 加权最小二乘的权重, 见 edge_weights),
    每个节点两条加速度约束(c = MARGIN * a_total * dt^2):
    |[D2 Q, 0] + dE| <= c(喷嘴端点 = 路径 + 抬高/转头)和 |D2 Q| <= c(路径本身; 之后再把抬高/转头平滑掉, 端点也不会超)。
    每段两条速度约束(cv = MARGIN * v_top * dt): |[D1 Q, 0] + dE1| <= cv(喷嘴端点)和 |D1 Q| <= cv(路径本身)。
    D1 Q / dt 是速度曲线(二次 B 样条)的控制点, 曲线落在它们的凸包里, 所以节点之间的速度也约束住了。
    首末两个控制点固定, 但它们之间那段的速度随时间尺度变, 所以也在约束里(初始路线按同样的余量定速度, 一开始就满足)。
    dE1: 喷嘴抬高/转头在相邻控制点之间的位移 (n_ctrl - 1, 3); None = 0。
    控制点在基板外扩一个喷斑半径的范围内, 时间尺度每轮最多变 1.5 倍。返回 (Q, log 时间尺度)。
    时间尺度变量放大 ts 倍再交给优化器: 它的梯度是所有点的和, 不放大的话比单个控制点大几千倍, L-BFGS 收敛极慢。
    """
    free = ~fixed
    x0p, x1p, y0p, y1p = pl.plate
    pad = pl.R0 + 2.0
    ts = float(np.sqrt(2 * free.sum()))
    bounds = ([(x0p - pad, x1p + pad), (y0p - pad, y1p + pad)] * int(free.sum())
              + [(ts * (ldt - np.log(1.5)), ts * (ldt + np.log(1.5)))])
    amax, vmax = MARGIN * pl.a_total * 1000.0, MARGIN * pl.v_top
    size, nk = dep.nx * dep.ny, D2.shape[0]
    D1 = sparse.diags([-1.0, 1.0], [0, 1], shape=(len(Q) - 1, len(Q))).tocsr()
    nv = D1.shape[0]
    dE1 = np.zeros((nv, 3)) if dE1 is None else dE1

    def unpack(x):
        Qn = Q.copy()
        Qn[free] = x[:-1].reshape(-1, 2)
        return Qn, dt0 * np.exp(x[-1] / ts)

    def accel(Qn, dt):
        """两组约束叠在一起: 前 nk 行是喷嘴端点(路径 + dE), 后 nk 行是路径本身。"""
        A2 = D2 @ Qn
        A3 = np.vstack((np.column_stack((A2, np.zeros(nk))) + dE, np.column_stack((A2, np.zeros(nk)))))
        return A3, np.sum(A3 * A3, axis=1) / (amax * dt * dt) ** 2

    def speed(Qn, dt):
        """速度约束, 两组叠在一起: 前 nv 行是喷嘴端点(路径 + dE1), 后 nv 行是路径本身。"""
        V2 = D1 @ Qn
        V3 = np.vstack((np.column_stack((V2, np.zeros(nv))) + dE1, np.column_stack((V2, np.zeros(nv)))))
        return V3, np.sum(V3 * V3, axis=1) / (vmax * dt) ** 2

    def make(mu, muv, rho):
        def fun(x):
            Qn, dt = unpack(x)
            wgt = dt / SUB
            idx, w, wx, wy = dep.stencil(samples @ Qn)
            H = eta * dep.conv(np.bincount(idx.ravel(), (w * wgt).ravel(), minlength=size).reshape(dep.ny, dep.nx))
            r = H - target
            F = 0.5 * np.sum(W * r * r) / nref
            gR = (dep.conv(eta * W * r).ravel() / nref)[idx]
            gQ = samples.T @ (wgt * np.column_stack((np.sum(gR * wx, axis=1), np.sum(gR * wy, axis=1))))
            g_dt = np.sum(W * r * H) / nref
            A3, a2 = accel(Qn, dt)
            z = np.maximum(0.0, a2 - 1.0 + mu / rho)
            F += 0.5 * rho * np.sum(z * z) + 0.5 * LAM * np.mean(a2)
            c = (2.0 * rho * z + LAM / len(a2)) / (amax * dt * dt) ** 2
            gA = c[:, None] * A3[:, :2]
            gQ = gQ + D2.T @ (gA[:nk] + gA[nk:])
            g_dt += np.sum((rho * z + 0.5 * LAM / len(a2)) * (-4.0 * a2))
            V3, v2 = speed(Qn, dt)                                   # v2 ∝ dt^-2: 对 log dt 的导数是 -2 v2
            zv = np.maximum(0.0, v2 - 1.0 + muv / rho)
            F += 0.5 * rho * np.sum(zv * zv)
            gV = (2.0 * rho * zv / (vmax * dt) ** 2)[:, None] * V3[:, :2]
            gQ = gQ + D1.T @ (gV[:nv] + gV[nv:])
            g_dt += np.sum(rho * zv * (-2.0 * v2))
            return F, np.r_[gQ[free].ravel(), g_dt / ts]
        return fun

    mu, muv, rho, x = np.zeros(2 * nk), np.zeros(2 * nv), 10.0, np.r_[Q[free].ravel(), ldt * ts]
    for _ in range(10):
        x = minimize(make(mu, muv, rho), x, jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=ITERS, maxcor=20)).x
        Qn, dt = unpack(x)
        a2, v2 = accel(Qn, dt)[1], speed(Qn, dt)[1]
        mu = np.maximum(0.0, mu + rho * (a2 - 1.0))
        muv = np.maximum(0.0, muv + rho * (v2 - 1.0))
        if max(np.sqrt(a2.max()), np.sqrt(v2.max())) - 1.0 < 2e-3:
            break
        rho *= 4.0
    return Qn, float(x[-1] / ts)


def motion_points(Q, n_ctrl, dt):
    """B 样条轨迹 -> 1 ms 一个点 (N,3): x, y, 层号(0)。"""
    n = int((n_ctrl - 3) * dt / STEP_TIME_S)
    P = bspline_matrix(n_ctrl, (np.arange(n) + 0.5) * STEP_TIME_S / dt) @ Q
    return np.column_stack((P, np.zeros(n)))


def gain_map(h_sim, H_lin):
    """仿真高度 / 线性模型高度, 只在线性模型有沉积的地方算, 平滑(约 1 mm)后限制在 0.3-2, 其余地方为 1。"""
    from scipy.ndimage import gaussian_filter
    on = H_lin > 0.05 * H_lin.max()
    wgt = gaussian_filter(on.astype(float), 2.0)
    eta = gaussian_filter(np.where(on, h_sim / np.maximum(H_lin, 1e-9), 0.0), 2.0) / np.maximum(wgt, 1e-9)
    return np.clip(np.where(wgt > 0.05, eta, 1.0), 0.3, 2.0)


# -------------------------------------------------------------------- 仿真和喷嘴运动
def extra_motion(standoff, rise, axis):
    """喷嘴端点相对喷涂点多出来的运动 (N,3): (0, 0, 抬高量) - 喷距 * 喷流方向。axis=None 表示喷嘴竖直。"""
    if axis is None:
        return np.column_stack((np.zeros_like(rise), np.zeros_like(rise), rise))
    return np.column_stack((-standoff * axis[:, 0], -standoff * axis[:, 1], rise - standoff * axis[:, 2]))


def with_motion(pts, z, A):
    """轨迹点 (N,3) 加上喷嘴抬高量和喷流方向: (N,4) 或 (N,7)。"""
    return np.column_stack((pts[:, :3], z)) if A is None else np.column_stack((pts[:, :3], z, A))


def simulate(pl, sim, pts, path_acc, path_vel=None):
    """
    用快速模型执行一条 1 ms 轨迹, 返回 (高度图, 每个点喷嘴的抬高量 mm, 喷流方向或 None)。
    先让喷嘴跟着涂层走一遍得到抬高曲线和喷头方向, 平滑到喷嘴端点加速度和速度不超限(smooth_nozzle_motion),
    再按平滑后的执行。path_vel: 相邻 1 ms 点之间路径的速度 mm/s (N-1,3); None = 不查速度。
    """
    sim.reset()
    sim.run(pts[:, :2])
    z, A = smooth_nozzle_motion(sim.rise, sim.axis if pl.tilt else None, path_acc, pl.standoff, pl.a_total,
                                path_vel, pl.v_top)
    sim.reset()
    sim.run(pts[:, :2], rise=z, axis=A)
    return sim.h.copy(), z, A


def smooth_nozzle_motion(rise, axis, path_acc, standoff, a_total, path_vel=None, v_top=None):
    """
    喷嘴抬高曲线和喷头方向: 涂层高度、表面法向在喷嘴下方变化太快时机械臂跟不上, 在 |路径加速度 + 抬高/转头的加速度|
    超过 a_total 的地方(不留余量; 前后各 25 ms, 再往外 50 ms 内逐渐过渡)做 21 ms 滑动平均, 反复做到整条轨迹都不超;
    400 次还不行就整条平滑(路径本身不超限, 一定收敛)。方向平均后再归一化, 倾斜角不会超过原来的上限。
    给了 path_vel 时, 喷嘴端点速度 |路径速度 + 抬高/转头的速度| 超过 v_top 的地方也一样平滑(路径本身留了 MARGIN 的余量;
    平滑后是否真的不超, 由 cs_plan3d 的统计核对)。
    path_acc: 每个 1 ms 点路径的加速度 mm/s2 (N,3); path_vel: 相邻点之间路径的速度 mm/s (N-1,3)。
    """
    z = np.asarray(rise, dtype=float).copy()
    A = None if axis is None else np.asarray(axis, dtype=float).copy()
    kernel = np.ones(21) / 21.0
    smooth = lambda v: np.convolve(np.pad(v, 10, mode="edge"), kernel, mode="valid")
    lim = 1.0 * a_total * 1000.0
    for it in range(1500):
        if len(z) < 3:
            break
        E = extra_motion(standoff, z, A)
        bad = np.zeros(len(z), dtype=bool)
        bad[1:-1] = np.linalg.norm(np.diff(E, 2, axis=0) / STEP_TIME_S ** 2 + path_acc[1:-1], axis=1) > lim
        if path_vel is not None:
            fast = np.linalg.norm(np.diff(E, axis=0) / STEP_TIME_S + path_vel, axis=1) > v_top
            bad[:-1] |= fast
            bad[1:] |= fast
        if not bad.any():
            break
        w = np.ones(len(z))
        if it < 400:
            hard = (np.convolve(bad.astype(float), np.ones(51), mode="same") > 0).astype(float)
            w = np.clip(np.convolve(hard, np.ones(101) / 51.0, mode="same"), 0.0, 1.0)
        z = z + w * (smooth(z) - z)
        if A is not None:
            As = A + w[:, None] * (np.column_stack([smooth(A[:, i]) for i in range(3)]) - A)
            A = As / np.linalg.norm(As, axis=1, keepdims=True)
    return z, A

"""
从目标形状生成一条初始路线(运动规划的起点), 只用几何和平基板上的线性沉积:

  footprint           目标轮廓: 高度超过最高处 FOOT_LEVEL 倍的区域(shapely 多边形, 可以带洞、几块分开)
  principal_angle     形状长轴的方向(最小外接矩形的长边)
  pass_lines          沿某个方向的平行笔画: 间距 track_step, 只在轮廓里, 两头离轮廓半个间距, 被洞切开就分成几笔
  pass_direction      笔画段数(= 掉头次数)最少的方向
  ring_paths          轮廓逐层往里缩(间距 track_step), 每层的边界是一圈(沿轮廓走, 没有掉头)
  build_route         把笔画或圈串成一条连续路线(全程出粉, 中间不能断): 顺着切线从基板边直线进、直线出;
                      段与段之间的连接在目标内部走最短路; 笔画的先后和方向用贪心 + 2-opt / or-opt 排,
                      圈按离得最近的下一圈、斜着接上
  initial_trajectory  路线 + 平基板上解一次走速 -> 1 ms 轨迹。走速的加速度只在 1 mm 一个的路线节点上检查,
                      实际轨迹在掉头处会超, 所以它只当运动规划的起点用。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.sparse.linalg import splu

from cs_process import STEP_TIME_S

FOOT_LEVEL = 0.10       # 目标高度超过最高处这个倍数的区域算作目标轮廓(数值设置)
DIR_STEP = 5.0          # 找掉头最少的方向时, 每隔这么多度试一次
ROUTE_SMOOTH = 1.5      # 整条路线按这个间距 mm 重采样再磨圆, 消掉接头处的急弯(数值设置)
CROSS_COST = 10.0       # 进出的直线每经过目标 1 mm, 相当于多走这么多 mm(数值设置)
TURN_COST = 3.0         # 排顺序时每转 1 rad 的弯相当于多走这么多 mm(数值设置; 弯越急越要减速、越容易堆料)
ORDER_STARTS = 8        # 排笔画顺序时从几个不同的起点各排一遍
RING_SKIP = 3           # 每一圈少走最后这么多个点(约 mm), 提前斜着换到下一圈, 免得起点附近重复喷(数值设置)
TURN_AN = 0.8           # 解初始走速: 弯道上法向加速度 v^2/r 最多用到 a_max 的这个倍数
TURN_AT = 0.6           # 解初始走速: 弯道上切向加速度最多用到 a_max 的这个倍数(0.8^2 + 0.6^2 = 1)
CURVED_R = 30.0         # 曲率半径小于这个值 mm 的地方算弯道
PATH_SMOOTH = 0.01      # 解初始走速: 相邻两段单遍厚度之差的平滑权重(数值设置)
PATH_ROUGH = 1e-5       # 解初始走速: 节点走速二阶差分的惩罚(数值设置), 压掉对涂层没有影响的"一快一慢"锯齿
ALPHAS = (1.0, 0.5, 0.25, 0.1)   # 解初始走速: 线搜索步长


# -------------------------------------------------------------------- 几何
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


def footprint(T_fine, fx, fy):
    """目标轮廓(shapely 多边形, 可以带洞、可以几块): 目标高度超过最高处 FOOT_LEVEL 倍的区域。"""
    from contourpy import FillType, contour_generator
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    points, offsets = contour_generator(fx, fy, T_fine, fill_type=FillType.OuterOffset).filled(
        FOOT_LEVEL * float(T_fine.max()), np.inf)
    polys = []
    for p, o in zip(points, offsets):
        rings = [p[o[i]:o[i + 1]] for i in range(len(o) - 1)]
        if len(rings[0]) >= 4:
            polys.append(Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4]))
    return unary_union(polys).buffer(0)


def principal_angle(foot):
    """目标轮廓最小外接矩形长边的方向(弧度)。"""
    c = np.asarray(foot.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    return float(np.arctan2(e[1], e[0]))


def pass_lines(foot, theta, step, phase=0.0):
    """
    沿方向 theta 的平行笔画: 线间距 step, 最外两条离轮廓半个间距; 每条线和目标轮廓相交的每一段是一笔,
    两头各缩进半个间距(掉头留在轮廓里面)。带洞的形状, 一条线会被洞切成几笔。
    phase in [0, 1): 多层错位时的横向相位偏移(占一个间距的比例); phase > 0 时各线落在上一层相邻线的空隙里。
    """
    from shapely.geometry import LineString
    u, nrm = np.array([np.cos(theta), np.sin(theta)]), np.array([-np.sin(theta), np.cos(theta)])
    pts = np.vstack([np.asarray(p.exterior.coords) for p in getattr(foot, "geoms", [foot]) if p.geom_type == "Polygon"])
    pn, pu = pts @ nrm, pts @ u
    half, mid = 0.5 * (pu.max() - pu.min()) + 10.0, 0.5 * (pu.max() + pu.min())
    if phase > 1e-9:
        offs = list(np.arange(pn.min() + (0.5 + phase) * step, pn.max() - 0.5 * step + 1e-9, step))
        if not offs:
            return pass_lines(foot, theta, step, 0.0)
    else:
        offs = list(np.arange(pn.min() + 0.5 * step, pn.max() - 0.5 * step + 1e-9, step))
        if not offs or (pn.max() - 0.5 * step) - offs[-1] > 0.4 * step:
            offs.append(pn.max() - 0.5 * step)
    out = []
    for o in offs:
        seg = foot.intersection(LineString([o * nrm + (mid - half) * u, o * nrm + (mid + half) * u]))
        for part in getattr(seg, "geoms", [seg]):
            if part.geom_type != "LineString" or part.length < step + 2.0:
                continue
            a, b = np.asarray(part.coords)[0], np.asarray(part.coords)[-1]
            v = (b - a) / np.hypot(*(b - a))
            out.append(_densify(np.array([a + 0.5 * step * v, b - 0.5 * step * v]), 1.0))
    if not out and phase > 1e-9:
        return pass_lines(foot, theta, step, 0.0)
    return out


def pass_direction(foot, step):
    """笔画段数(掉头和连接的次数)最少的方向, 每隔 DIR_STEP 度试一次; 段数相同时取最接近形状长轴的。只用几何。"""
    axis = principal_angle(foot)
    best = None
    for th in np.radians(np.arange(0.0, 180.0, DIR_STEP)):
        off = abs((th - axis + np.pi / 2) % np.pi - np.pi / 2)      # 和长轴的夹角
        key = (len(pass_lines(foot, th, step)), off)
        if best is None or key < best[0]:
            best = (key, float(th))
    return best[1]


def ring_paths(foot, step, phase=0.0):
    """
    轮廓逐层往里缩: 第一层缩 (0.5 + phase) * step, 以后每层再缩 step; 每层多边形的边界(外边和洞边)各是一圈路径。
    最后剩下的细芯(比一个间距窄、但离最内一圈超过半个间距)也补上它的边界。带洞、分叉、几块分开的形状都适用。
    """
    def rings_of(geom):
        out = []
        for poly in getattr(geom, "geoms", [geom]):
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            for ring in (poly.exterior, *poly.interiors):
                if ring.length >= 3.0:
                    out.append(np.asarray(ring.coords)[:-1])
        return out

    rings, d, last = [], (0.5 + phase) * step, None
    while True:
        inner = foot.buffer(-d)
        if inner.is_empty:
            break
        rings += rings_of(inner)
        last, d = d, d + step
    if last is not None:
        core = foot.buffer(-(last + 0.5 * step))
        if not core.is_empty:
            rings += rings_of(core)
    if not rings and phase > 1e-9:
        return ring_paths(foot, step, 0.0)
    return [_smooth_closed(r) for r in rings if len(r) >= 3]


# -------------------------------------------------------------------- 串成一条路线
def build_route(foot, pieces, closed, plate, cx, cy, g, R0, extra_layers=()):
    """
    把一段段路径串成一条连续路线(折线, 约 1 mm 一个点)。pieces: 第一层的平行笔画(closed=False)或圈(closed=True);
    extra_layers: 后续各层的笔画/圈列表(多层错位叠加时层间在目标内部直接衔接, 全程只从基板边进一次、出一次)。
      入口: 顺着切线从基板边直线进来(笔画只能从两头进, 圈可以从任意一点、两个方向进);
      出口: 同样顺着最后一层某一点的切线直线出去(哪条边都行)。选直线短、经过目标少的(每经过目标 1 mm 按多走 CROSS_COST mm 算);
            出口还要避开进来的那条线。
      连接: 在目标轮廓里走最短路(网格上的 Dijkstra), 不跨空白处; 只有几块分开的形状之间才走直线。
      笔画的顺序: 端点 u = 2k + e(第 k 笔的头 e=0 / 尾 e=1); 代价 = 进来 + 各段连接(长度 + TURN_COST * 拐弯) + 出去。
            从进来最便宜的 ORDER_STARTS 个端点各贪心排一遍, 再交替做 2-opt(把中间一串倒过来走; 连接代价两个方向
            相同, 只看两头)和 or-opt(把连着的 1-3 笔挪到别处)到不再下降, 取最好的。
      圈的顺序: 每走完一圈(圈够大时最后 RING_SKIP 个点不走), 去沿目标内部离得最近的下一圈, 在最近点前后挑一个连接点,
            斜着接上、离开和进入都不急转。
    """
    all_layers = [pieces, *extra_layers]
    import shapely
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import KDTree as cKDTree
    from shapely.geometry import LineString
    x0, x1, y0, y1 = plate
    X, Y = np.meshgrid(cx, cy)
    inside = shapely.contains_xy(foot.buffer(0.5 * g), X, Y)        # 目标内部的网格图(8 邻接), 连接线在上面找最短路
    node = -np.ones(inside.shape, dtype=int)
    node[inside] = np.arange(int(inside.sum()))
    ny, nx = node.shape
    rows, cols, wts = [], [], []
    for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):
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

    def angle(u, v):
        return float(np.arccos(np.clip(np.dot(u, v) / max(np.hypot(*u) * np.hypot(*v), 1e-12), -1.0, 1.0)))

    def ring_tangents(R):
        return unit(np.roll(R, -1, axis=0) - np.roll(R, 1, axis=0))

    def ends(seq, k, leave=False):
        """
        第 k 段上可以开始走(leave=True: 可以离开)的点和方向: 圈的每个点两个方向都行; 笔画只有两头,
        方向是从那一头走进笔画(leave=True: 从那一头沿笔画走出去)。
        """
        R = seq[k]
        if closed:
            t, idx = ring_tangents(R), np.arange(len(R))
            return np.r_[idx, idx], np.vstack((t, -t))
        t = unit(np.array([R[1] - R[0], R[-2] - R[-1]]))
        return np.array([0, len(R) - 1]), (-t if leave else t)

    def walk(R):
        """走完一圈: 从 R[0] 出发, 圈够大时最后 RING_SKIP 个点不走。返回走过的点和最后两个点。"""
        if len(R) > 2 * RING_SKIP + 6:
            part = R[1:len(R) - RING_SKIP + 1]
            return part, part[-1].copy(), part[-2].copy()
        part = np.vstack((R[1:], R[:1]))
        return part, R[0].copy(), R[-1].copy()

    def order(lines):
        """每笔进入的端点, 按走的先后。"""
        nl = len(lines)
        Pe = np.array([[R[0], R[-1]] for R in lines]).reshape(-1, 2)
        Dn = unit(np.array([[R[1] - R[0], R[-2] - R[-1]] for R in lines]).reshape(-1, 2))   # 从端点 u 走进这一笔的方向
        cells = tree.query(Pe)[1]
        G = dijkstra(graph, directed=False, indices=cells)[:, cells]
        link = Pe[None, :, :] - Pe[:, None, :]
        eu = np.hypot(link[..., 0], link[..., 1])
        G = np.where(np.isfinite(G), G, 1e6 + eu)
        turn = np.where(eu < 1e-9, angles(-Dn[:, None, :], Dn[None, :, :]),
                        angles(-Dn[:, None, :], link) + angles(link, Dn[None, :, :]))
        C = G + TURN_COST * turn                                     # 从端点 u 离开, 到端点 v 进入
        lam = to_plate(Pe, -Dn)                                      # 从端点 u 进来/出去的直线(同一条线)
        Xin = lam + CROSS_COST * crossing(Pe - lam[:, None] * Dn, Pe)
        Xout = (G + Xin[None, :]).min(axis=1)                        # 从端点 u 离开后连到某个端点再出去

        def total(t):
            t = np.asarray(t)
            return Xin[t[0]] + C[t[:-1] ^ 1, t[1:]].sum() + Xout[t[-1] ^ 1]

        def greedy(u0):
            tour, left = [u0], set(range(nl))
            left.discard(u0 // 2)
            while left:
                cand = [2 * k + e for k in left for e in (0, 1)]
                tour.append(min(cand, key=lambda v: C[tour[-1] ^ 1, v]))
                left.discard(tour[-1] // 2)
            return tour

        def improve(tour):
            while True:
                improved = True
                while improved:                                      # 2-opt
                    improved = False
                    for i in range(nl):
                        for j in range(i, nl):
                            old = ((C[tour[i - 1] ^ 1, tour[i]] if i > 0 else Xin[tour[i]])
                                   + (C[tour[j] ^ 1, tour[j + 1]] if j < nl - 1 else Xout[tour[j] ^ 1]))
                            new = ((C[tour[i - 1] ^ 1, tour[j] ^ 1] if i > 0 else Xin[tour[j] ^ 1])
                                   + (C[tour[i], tour[j + 1]] if j < nl - 1 else Xout[tour[i]]))
                            if new < old - 1e-9:
                                tour[i:j + 1] = [u ^ 1 for u in tour[i:j + 1][::-1]]
                                improved = True
                best_t, best_c = tour, total(tour)                   # or-opt: 把连着的 1-3 笔挪到别处(可以倒过来走)
                for size in (1, 2, 3):
                    for j in range(nl - size + 1):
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

        best = None
        for u0 in np.argsort(Xin)[:min(ORDER_STARTS, 2 * nl)]:
            t = improve(greedy(int(u0)))
            if best is None or total(t) < best[0]:
                best = (total(t), t)
        return best[1]

    def walk_rings(seq, todo, out, cur, before):
        while todo:
            src = int(tree.query(cur)[1])
            dist, pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
            go, best = cur - before, None
            for k in todo:                                           # 沿目标内部离得最近的下一圈
                dk = dist[tree.query(seq[k])[1]]
                i = int(np.argmin(dk))
                val = dk[i] if np.isfinite(dk[i]) else 1e6 + float(np.hypot(*(seq[k][i] - cur)))
                if best is None or val < best[0]:
                    best = (val, k, i)
            _, k, i = best
            R = seq[k]
            t_n, pick = ring_tangents(R), None                       # 在最近点前后挑连接点: 斜着过去, 离开和进入都不急转
            for half in (8, 16):
                for j in (np.arange(-half, half + 1) + i) % len(R):
                    link = R[j] - cur
                    if np.hypot(*link) < 1e-9 or not fat.contains(LineString([cur, R[j]])):
                        continue
                    a_out = angle(go, link)
                    if a_out > np.radians(100.0):
                        continue
                    c_ = np.hypot(*link) + TURN_COST * (a_out + min(angle(link, t_n[j]), angle(link, -t_n[j])))
                    if pick is None or c_ < pick[0]:
                        pick = (c_, int(j))
                if pick is not None:
                    break
            if pick is not None:
                i = pick[1]
            R = np.roll(R, -i, axis=0)
            conn = connector(cur, R[0], pred, src)
            come = R[0] - (conn[-2] if len(conn) >= 2 else (cur if len(conn) == 1 else before))
            if np.dot(come, R[1] - R[0]) < 0:
                R = np.vstack((R[:1], R[:0:-1]))
            part, cur, before = walk(R)
            out += [conn, part]
            todo.remove(k)
        return cur, before

    out = []
    for l_idx, seq in enumerate(all_layers):
        if not closed:                                               # 笔画: 按 order() 的顺序走; 后续层选离当前位置更近的一头接上
            tour = order(seq)
            if l_idx > 0:
                src = int(tree.query(cur)[1])
                dist = dijkstra(graph, directed=False, indices=src)
                p_fwd = seq[tour[0] // 2][0 if tour[0] % 2 == 0 else -1]
                u_rev = tour[-1] ^ 1
                p_rev = seq[u_rev // 2][0 if u_rev % 2 == 0 else -1]
                d_fwd = dist[tree.query(p_fwd)[1]]
                d_rev = dist[tree.query(p_rev)[1]]
                if (d_rev if np.isfinite(d_rev) else 1e6 + np.hypot(*(p_rev - cur))) < (
                        d_fwd if np.isfinite(d_fwd) else 1e6 + np.hypot(*(p_fwd - cur))):
                    tour = [u ^ 1 for u in tour[::-1]]
            for u in tour:
                k, e = divmod(u, 2)
                R = seq[k] if e == 0 else seq[k][::-1]
                if not out:                                          # 第一层第一笔: 顺着笔画方向从基板边直线进来
                    t_in = unit(R[1] - R[0])
                    lam = float(to_plate(R[:1], -t_in[None, :])[0])
                    out = [_densify(np.array([R[0] - lam * t_in, R[0]]), 1.0), R[1:]]
                    entry = LineString([R[0] - lam * t_in, R[0]])
                else:
                    src = int(tree.query(cur)[1])
                    pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)[1]
                    out += [connector(cur, R[0], pred, src), R[1:]]
                cur, before = R[-1].copy(), R[-2].copy()
        else:                                                        # 圈: 第一层先找入口, 之后各圈及后续层均就近顺切线衔接
            if l_idx == 0:
                best = None
                for k in range(len(seq)):
                    idx, t = ends(seq, k)
                    p = seq[k][idx]
                    lam = to_plate(p, -t)
                    cost = lam + CROSS_COST * crossing(p - lam[:, None] * t, p)
                    j = int(np.argmin(cost))
                    if best is None or cost[j] < best[0]:
                        best = (float(cost[j]), k, int(idx[j]), t[j], float(lam[j]))
                _, first, e, t_in, lam = best
                R = np.roll(seq[first], -e, axis=0)
                if np.dot(R[1] - R[0], t_in) < 0:                   # 顺着进来的方向绕这一圈
                    R = np.vstack((R[:1], R[:0:-1]))
                part, cur, before = walk(R)
                out = [_densify(np.array([R[0] - lam * t_in, R[0]]), 1.0), part]
                entry = LineString([R[0] - lam * t_in, R[0]])
                todo = [k for k in range(len(seq)) if k != first]
            else:
                todo = list(range(len(seq)))
            cur, before = walk_rings(seq, todo, out, cur, before)

    # 出口: 顺着最后一层某一笔的方向直线出去; 在目标附近和进来的直线挨着(一个喷斑半径以内)的部分也算作经过目标
    last_seq = all_layers[-1]
    src = int(tree.query(cur)[1])
    dist, pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
    go, best = cur - before, None
    beside_in = entry.buffer(R0).intersection(foot.buffer(R0))
    for k in range(len(last_seq)):
        idx, t = ends(last_seq, k, leave=True)
        q = last_seq[k][idx]
        reach = dist[tree.query(q)[1]]
        lam = to_plate(q, t)
        link = q - cur
        near = np.hypot(*link.T) < 1e-9
        turns = np.where(near, angles(go[None, :], t), angles(go[None, :], link) + angles(link, t))
        line = shapely.linestrings(np.stack((q, q + lam[:, None] * t), axis=1))
        cost = (np.where(np.isfinite(reach), reach, 1e6 + np.hypot(*link.T)) + lam + TURN_COST * turns
                + CROSS_COST * (crossing(q, q + lam[:, None] * t) + shapely.length(shapely.intersection(line, beside_in))))
        j = int(np.argmin(cost))
        if best is None or cost[j] < best[0]:
            best = (float(cost[j]), q[j].copy(), t[j], float(lam[j]))
    _, q, t_out, lam = best
    out += [connector(cur, q, pred, src), _densify(np.array([q, q + lam * t_out]), 1.0)[1:]]
    P = np.vstack([pc for pc in out if len(pc)])
    P = P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 0.05]]
    return _smooth_open(P, ROUTE_SMOOTH)


# -------------------------------------------------------------------- 初始走速
def route_basis(P, cx, cy, g, flat, R0):
    """K: (求解网格点数, 路线段数), 每列 = 喷嘴沿这一段匀速走、共停留 1 s 在平基板上留下的高度。flat = Sim3D.flat。"""
    m = int(np.ceil(R0 / g)) + 2
    frac = ((np.arange(4) + 0.5) / 4.0)[:, None]
    rows, cols, vals = [], [], []
    for i in range(len(P) - 1):
        sub, mid = P[i] + (P[i + 1] - P[i]) * frac, 0.5 * (P[i] + P[i + 1])
        ix, iy = int(round((mid[0] - cx[0]) / g)), int(round((mid[1] - cy[0]) / g))
        i0, i1, j0, j1 = max(ix - m, 0), min(ix + m + 1, cx.size), max(iy - m, 0), min(iy + m + 1, cy.size)
        if i0 >= i1 or j0 >= j1:
            continue
        acc = sum(flat((cx[i0:i1] - q[0])[None, :] ** 2 + (cy[j0:j1] - q[1])[:, None] ** 2) for q in sub) / (4 * STEP_TIME_S)
        jj, ii = np.nonzero(acc > 0)
        rows.append((jj + j0) * cx.size + ii + i0); cols.append(np.full(jj.size, i)); vals.append(acc[jj, ii])
    shape = (cx.size * cy.size, len(P) - 1)
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape).tocsc()


def _qp(P, q, A, lo, hi, x, iters=800, rho=0.1, sigma=1e-6, alpha=1.6, eps=1e-3):
    """二次规划 min 1/2 x'Px + q'x, lo <= Ax <= hi, 用 ADMM 解(OSQP 的迭代格式, rho 自动调整)。x 是初值, 只要中等精度。"""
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


def _slow_to_limit(w, dp):
    """w = 各节点走速的平方。前向、后向各扫一遍, 相邻两节点相差超过 dp 的地方把快的那个减速。"""
    w = np.array(w, dtype=float)
    for i in range(1, w.size):
        w[i] = min(w[i], w[i - 1] + dp[i - 1])
    for i in range(w.size - 2, -1, -1):
        w[i] = min(w[i], w[i + 1] + dp[i])
    return w


def solve_speeds(K, T, L, line, w_cap, a_t, a, v_top, Q, track_step, iters=40, wt=None):
    """
    路线几何已定, 解各节点的走速。未知量 w = 节点走速的平方。
      每段的停留时间  u = 2 L / (v_a + v_b)      (段内匀加速)
      约束            |w_b - w_a| <= 2 a_t L, 4 <= w <= w_cap(弯道 v^2 <= TURN_AN a r, 以及 v_top^2)
      目标            |K u - T|^2 + PATH_SMOOTH * (相邻两段单遍厚度之差)^2 + PATH_ROUGH * (节点走速的二阶差分)^2
    高斯-牛顿: 每步解一个二次规划(_qp, 约束按行缩放), 沿这个方向线搜索; 没有改善时缩小信赖域再试。
    T: 目标(求解网格, 展平); line: 各段中点处的目标高度(只用来给初值); Q: 平基板沉积体积流量 mm3/s;
    wt: 每个网格点误差的权重(加权最小二乘, 展平), None = 都是 1。
    """
    if wt is not None:                                               # |sqrt(wt) (K u - T)|^2
        sw = np.sqrt(wt)
        K, T = sparse.diags(sw) @ K, sw * T
    nseg = len(L)
    nn = nseg + 1
    na, nb = np.arange(nseg), np.arange(1, nn)
    lo_w, hi_w = np.full(nn, 4.0), np.minimum(v_top ** 2, w_cap)
    lo_w = np.minimum(lo_w, hi_w)
    c_node = 2.0 * a_t * L
    v = np.clip(Q / (np.maximum(line, 1e-6) * track_step), 2.0, v_top)     # 初值: 这里该喷多厚 -> 走速
    w = np.r_[v[0], 0.5 * (v[:-1] + v[1:]), v[-1]] ** 2

    def feasible(w):
        return _slow_to_limit(np.clip(w, lo_w, hi_w), c_node)

    def dwell(w):
        v = np.sqrt(w)
        return np.where(v[na] + v[nb] > 0, 2.0 * L / np.maximum(v[na] + v[nb], 1e-12), 2.0 * np.sqrt(L / a))

    H, g0 = (K.T @ K).tocsc(), -(K.T @ T)
    r = np.arange(nseg - 1)
    Du = sparse.csr_matrix((np.r_[-np.ones(nseg - 1), np.ones(nseg - 1)], (np.r_[r, r], np.r_[r, r + 1])), shape=(nseg - 1, nseg))
    H = (H + PATH_SMOOTH * (Q / track_step) ** 2 * (Du.T @ Du)).tocsc()
    mid = np.arange(1, nn - 1)
    r = np.arange(mid.size)
    D2 = sparse.csr_matrix((np.r_[np.ones(mid.size), -2.0 * np.ones(mid.size), np.ones(mid.size)],
                            (np.r_[r, r, r], np.r_[mid - 1, mid, mid + 1])), shape=(mid.size, nn))
    R2 = (PATH_ROUGH * (D2.T @ D2)).tocsr()

    def cost(w):
        u, v = dwell(w), np.sqrt(w)
        return float(u @ (H @ u) + 2.0 * (u @ g0) + v @ (R2 @ v))

    w = feasible(w)
    eye = sparse.identity(nn, format="csr")
    r = np.arange(nseg)
    tr = 1.0                                                         # 信赖域: 每步允许的相对变化的倍数
    for _ in range(iters):
        u, v = dwell(w), np.sqrt(w)
        f0, scale = cost(w), np.maximum(w, 30.0 ** 2)                # 变量按自身大小缩放: w = w0 + scale * delta
        d = np.maximum(v[na] + v[nb], 1e-9)
        J = sparse.csr_matrix((np.r_[-L / (v[na] * d ** 2) * scale[na], -L / (v[nb] * d ** 2) * scale[nb]],
                               (np.r_[r, r], np.r_[na, nb])), shape=(nseg, nn))           # du / dw (缩放后)
        Jv = sparse.csr_matrix((scale / (2.0 * v), (np.arange(nn), np.arange(nn))), shape=(nn, nn))   # dv / dw
        P = (2.0 * (J.T @ H @ J + Jv.T @ R2 @ Jv)).tocsc()
        P = P + (1e-6 * P.diagonal().mean() + 1e-12) * sparse.identity(nn, format="csc")
        q = 2.0 * (J.T @ (H @ u + g0) + Jv.T @ (R2 @ v))
        gap = w[nb] - w[na]
        D = sparse.csr_matrix((np.r_[scale[nb], -scale[na]], (np.r_[r, r], np.r_[nb, na])), shape=(nseg, nn))
        lo = np.r_[np.maximum((lo_w - w) / scale, -0.6 * tr), -c_node - gap]
        hi = np.r_[np.minimum((hi_w - w) / scale, 1.5 * tr), c_node - gap]
        hi = np.maximum(hi, lo)
        A = sparse.vstack([eye, D]).tocsr()
        rn = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())  # 每行约束除以自身的范数
        rn[rn == 0] = 1.0
        A, lo, hi = sparse.diags(1.0 / rn) @ A, lo / rn, hi / rn
        step = scale * _qp(P, q, A.tocsc(), lo, hi, np.zeros(nn), iters=600)
        for alpha in ALPHAS:
            trial = feasible(w + alpha * step)
            if cost(trial) < f0 - 1e-6 * abs(f0):
                w = trial
                tr = min(1.0, 2.0 * tr)
                break
        else:
            if tr > 1e-3:
                tr *= 0.25
                continue
            break
    return w


def beyond_edge(v, a, R0):
    """
    喷嘴以走速 v 越过基板边缘后(或进入前)在基板外的位置: 到边缘的距离, 1 ms 一个点, 只取离边缘不到一个喷斑半径的
    那些(更远处喷斑已经完全落在基板外)。基板外喷嘴以加速度 a 减速到停(进入时是反过来的加速)。
    """
    t = np.arange(0.5 * STEP_TIME_S, R0 / v * 2.0 + STEP_TIME_S, STEP_TIME_S)
    t = t[t < v / a]
    d = v * t - 0.5 * a * t ** 2
    return d[d < R0]


def route_points(P, w, L, a, R0):
    """
    路线 -> 1 ms 一个点的轨迹 (N,3): x, y, 层号(0)。喷涂点沿穿过各节点的三次样条走(不是节点之间的折线, 那样节点处是
    尖角); 每段内匀加速, 每个 1 ms 时刻走到的弧长按解析式算。进出基板时基板外的那一小段见 beyond_edge。
    """
    v = np.sqrt(w)
    Sn = np.r_[0.0, np.cumsum(L)]
    va, vb = v[:-1], v[1:]
    rest = va + vb <= 0                                              # 从静止到静止: 前一半加速, 后一半减速
    acc = np.where(rest, 0.0, (vb * vb - va * va) / (2.0 * L))
    with np.errstate(divide="ignore", invalid="ignore"):
        dur = np.where(rest, 2.0 * np.sqrt(L / a),
                       np.where(np.abs(acc) < 1e-9, L / np.maximum(va, 1e-12), (vb - va) / np.where(acc == 0, 1.0, acc)))
    pre, t_pre = np.zeros((0, 2)), 0.0
    if v[0] > 0:                                                     # beyond_edge 的点在越过边缘前 0.5, 1.5, ... ms
        d = beyond_edge(v[0], a, R0)[::-1]
        pre, t_pre = P[0] - d[:, None] * (P[1] - P[0]) / L[0], STEP_TIME_S * d.size
    starts = t_pre + np.r_[0.0, np.cumsum(dur)[:-1]]
    node_t = np.r_[starts, starts[-1] + dur[-1]]
    marks = np.arange(t_pre + 0.5 * STEP_TIME_S, node_t[-1], STEP_TIME_S)
    seg = np.clip(np.searchsorted(starts, marks, side="right") - 1, 0, len(L) - 1)
    tau = np.minimum(marks - starts[seg], dur[seg])
    half = 0.5 * dur[seg]
    run = np.where(rest[seg], np.where(tau <= half, 0.5 * a * tau ** 2, L[seg] - 0.5 * a * (dur[seg] - tau) ** 2),
                   va[seg] * tau + 0.5 * acc[seg] * tau ** 2)
    u0, u1 = (P[1] - P[0]) / L[0], (P[-1] - P[-2]) / L[-1]            # 两端沿第一段/最后一段的方向, 和基板外的直线接上
    xy = CubicSpline(Sn, P, axis=0, bc_type=((1, u0), (1, u1)))(Sn[seg] + np.clip(run, 0.0, L[seg]))
    post = np.zeros((0, 2))
    if v[-1] > 0:                                                    # 越过边缘后: 接着 1 ms 一个点, 减速
        tau = marks[-1] + STEP_TIME_S * np.arange(1, int(np.ceil(2.0 * R0 / v[-1] / STEP_TIME_S)) + 2) - node_t[-1]
        tau = tau[tau < v[-1] / a]
        d = v[-1] * tau - 0.5 * a * tau ** 2
        post = P[-1] + d[d < R0, None] * u1
    out = np.vstack((pre, xy, post))
    return np.column_stack((out, np.zeros(len(out))))


def initial_trajectory(pl, S, flat, foot, theta=None, W=None, layers=1, v_top=None):
    """
    初始路线 + 平基板上解一次走速 -> (1 ms 轨迹 (N,3), 第一层段数)。theta = 平行笔画的方向(弧度); None = 一圈圈沿轮廓走。
    layers: 错位叠加的层数(>= 1), 第 l 层偏移 l / layers 个间距; 全部层串成一条连续路线一起解初始走速。
    pl: 规划器(用到 track_step, plate, solve_grid, R0, a_max, v_top, Q); S: 网格和目标(cs_plan3d.Planner3D.setup);
    W: 误差的权重(求解网格), None = 都是 1。v_top: 走速上限 mm/s, None = pl.v_top。
    """
    layers = max(1, int(layers))
    gen = (lambda ph: ring_paths(foot, pl.track_step, ph)) if theta is None else (
        lambda ph: pass_lines(foot, theta, pl.track_step, ph))
    layer_list = [gen(l / layers) for l in range(layers)]
    if not layer_list[0]:
        raise ValueError("目标太小或太窄: 轮廓往里缩半个轨道间距就没了")
    P = build_route(foot, layer_list[0], theta is None, pl.plate, S["cx"], S["cy"], pl.solve_grid, pl.R0,
                    extra_layers=layer_list[1:])
    L = np.hypot(*np.diff(P, axis=0).T)
    r, a = _radii(P), pl.a_max * 1000.0
    mids = 0.5 * (P[:-1] + P[1:])
    line = RegularGridInterpolator((S["cy"], S["cx"]), S["T"], bounds_error=False, fill_value=0.0)(mids[:, ::-1])
    K = route_basis(P, S["cx"], S["cy"], pl.solve_grid, flat, pl.R0)
    w = solve_speeds(K, S["T"].ravel(), L, line, w_cap=TURN_AN * a * r,
                     a_t=np.where(np.minimum(r[:-1], r[1:]) < CURVED_R, TURN_AT * a, a), a=a, v_top=pl.v_top if v_top is None else v_top, Q=pl.Q,
                     track_step=pl.track_step / layers, wt=None if W is None else W.ravel())
    return route_points(P, w, L, a, pl.R0), len(layer_list[0])

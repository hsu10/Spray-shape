"""
输入和输出:
  demo_targets      自带的示例形状(目标高度函数 T(X, Y), 单位 mm)
  target_from_stl   STL 模型 -> 目标高度函数(只认顶面; 可以先旋转、缩放、压成浮雕)
  robot_trajectory  喷涂点轨迹 + 喷嘴抬高 + 喷流方向 -> 喷嘴位置和转角(三维主仿真的轨迹格式, 也是给机械臂的)
  save              存轨迹(.npy)、路线表(.csv, 每 10 ms 一行)、高度图(.npz)
  figure            目标 / 仿真结果 / 误差 / 截面 / 轨迹 的总图
"""
from __future__ import annotations

import os as _os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.interpolate import RegularGridInterpolator

from _paths import OUT
from cs_process import STEP_TIME_S

DEFAULT_DEMOS = ["dome_30x20x3", "wedge_30x16x2.5", "two_bumps", "tian_40x6x1", "frustum_45x4"]


# -------------------------------------------------------------------- 示例形状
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


def demo_targets(plate):
    """自带的示例形状, 都放在基板中心。"""
    x0, x1, y0, y1 = plate
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def dome(X, Y):                                                  # 椭圆穹顶 30 x 20 mm, 高 3 mm
        return 3.0 * np.sqrt(np.clip(1 - ((X - xc) / 15) ** 2 - ((Y - yc) / 10) ** 2, 0, None))

    def wedge(X, Y):                                                 # 楔形: 沿 x 从 0 升到 2.5 mm 再陡降, 两侧 3 mm 过渡
        ramp = np.interp(X - xc, [-15, 10, 15], [0.0, 2.5, 0.0], left=0, right=0)
        return ramp * np.clip((8 - np.abs(Y - yc)) / 3.0, 0, 1)

    def two_bumps(X, Y):                                             # 两个高斯峰, 高 2.5 和 1.5 mm
        return (2.5 * np.exp(-(((X - xc + 7) / 5.5) ** 2 + ((Y - yc) / 6.5) ** 2))
                + 1.5 * np.exp(-(((X - xc - 8) / 4.5) ** 2 + ((Y - yc - 3) / 4.5) ** 2)))

    def tian(X, Y, L=40.0, W=6.0, H=1.0):                           # 田字: 外框 40 mm, 笔画宽 6 mm, 等高 1 mm
        c = (L - W) / 2.0
        near = lambda d: np.min(np.abs(d[..., None] - np.array([-c, 0.0, c])), axis=-1) <= W / 2
        dx, dy = X - xc, Y - yc
        return H * ((np.abs(dx) <= L / 2) & (np.abs(dy) <= L / 2) & (near(dx) | near(dy)))

    def frustum_45(X, Y):                                            # 四面都是 45° 坡的台: 顶 30 x 4 mm, 高 4 mm, 底 38 x 12 mm
        return np.clip(np.minimum(4.0, np.minimum(6.0 - np.abs(Y - yc), 19.0 - np.abs(X - xc))), 0.0, None)

    return {"dome_30x20x3": dome, "wedge_30x16x2.5": wedge, "two_bumps": two_bumps, "tian_40x6x1": tian,
            "frustum_45x4": frustum_45, "berlin_bear": _bear_relief(plate)}


# -------------------------------------------------------------------- STL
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


def target_from_stl(pl, path, at=None, base_z=None, rotate=(0.0, 0.0, 0.0), size=None, height=None):
    """
    STL 文件 -> (目标函数, 信息 dict)。目标函数直接交给 Planner3D.plan()。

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
    x0, x1, y0, y1 = pl.plate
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

    g = pl.grid                                                 # 高度图取在仿真网格上, 四周多留一圈 0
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


# -------------------------------------------------------------------- 输出
def section_point(T):
    """
    画截面用的点 (行, 列): 目标轮廓里离边最远的地方(形状的主体), 几处一样远时取中间那个。
    不用最高点: 浮雕的最高处常常在被截平的边上, 过那里的截面只看得到做不出来的竖直墙。
    """
    from scipy.ndimage import distance_transform_edt
    depth = distance_transform_edt(T > 0.02 * T.max())
    jj, ii = np.nonzero(depth >= 0.999 * depth.max())
    k = np.argsort(jj * T.shape[1] + ii)[jj.size // 2]
    return int(jj[k]), int(ii[k])


def robot_trajectory(pl, pts):
    """
    喷涂点轨迹 pts (N,3/4/7: x, y, 层, [抬高, [喷流方向]]) -> (6,N): 喷嘴位置 x, y, z(mm)和转角 rx, ry, rz(deg),
    即三维主仿真的轨迹格式。喷嘴在喷斑中心沿喷流反方向一个喷距处; 转角是主仿真的欧拉角 ZYX。
    """
    traj = np.zeros((6, len(pts)))
    rise = pts[:, 3] if pts.shape[1] > 3 else 0.0
    if pts.shape[1] >= 7:
        A = pts[:, 4:7]
        traj[0], traj[1] = pts[:, 0] - pl.standoff * A[:, 0], pts[:, 1] - pl.standoff * A[:, 1]
        traj[2] = pl.plate_z + rise - pl.standoff * A[:, 2]
        traj[3] = np.degrees(np.arcsin(np.clip(A[:, 1], -1.0, 1.0)))   # 绕 x 转
        traj[4] = np.degrees(np.arctan2(-A[:, 0], -A[:, 2]))          # 绕 y 转
    else:
        traj[0], traj[1] = pts[:, 0], pts[:, 1]
        traj[2] = pl.plate_z + pl.standoff + rise
    return traj


def save(pl, name, plan):
    """
    存到 outputs/: plan3d_<name>_traj.npy(1 ms 一个点的完整轨迹, 6 x N, 主仿真格式);
    plan3d_<name>_route.csv(每 10 ms 一行: 时刻、喷涂点、喷嘴位置、转角、走速); plan3d_<name>.npz(高度图和路线)。
    """
    S = plan["S"]
    traj = robot_trajectory(pl, plan["pts"])
    np.save(_os.path.join(OUT, f"plan3d_{name}_traj.npy"), traj)
    t_pts = (np.arange(len(plan["pts"])) + 0.5) * STEP_TIME_S
    at = lambda row: np.interp(plan["knot_t"], t_pts, row)
    P = plan["knots"]
    cols = [plan["knot_t"], P[:, 0], P[:, 1], at(traj[0]), at(traj[1]), at(traj[2]), at(traj[3]), at(traj[4]), plan["knot_v"]]
    np.savetxt(_os.path.join(OUT, f"plan3d_{name}_route.csv"), np.column_stack(cols), delimiter=",", fmt=["%.4f"] + ["%.3f"] * 8,
               header="t_s,x_mm,y_mm,nozzle_x_mm,nozzle_y_mm,nozzle_z_mm,rot_x_deg,rot_y_deg,v_mm_s", comments="")
    np.savez_compressed(_os.path.join(OUT, f"plan3d_{name}.npz"), route_t=plan["knot_t"], route_xy=P, route_v=plan["knot_v"],
                        x=S["fx"], y=S["fy"], height=plan["h"].astype(np.float32), target=S["T_fine"].astype(np.float32))


def figure(pl, plans, file_name):
    """每个目标一行: 目标、仿真结果、误差、过最高点的截面、轨迹(按走速着色)。存成 outputs/<file_name>.png。"""
    fig, axes = plt.subplots(len(plans), 5, figsize=(22, 3.9 * len(plans)), squeeze=False)
    for r, (name, plan) in enumerate(plans.items()):
        S, h, T = plan["S"], plan["h"], plan["S"]["T_fine"]
        ext = [S["fx"][0], S["fx"][-1], S["fy"][0], S["fy"][-1]]
        vmax = max(T.max(), h.max())
        for ax, img, title in ((axes[r, 0], T, f"{name}: target / mm"), (axes[r, 1], h, "simulated plan / mm")):
            im = ax.imshow(img, origin="lower", extent=ext, vmin=0, vmax=vmax, cmap="viridis", aspect="equal")
            ax.set_title(title); fig.colorbar(im, ax=ax, shrink=0.8)
        e = np.abs(h - T).max()
        im = axes[r, 2].imshow(h - T, origin="lower", extent=ext, vmin=-e, vmax=e, cmap="RdBu_r", aspect="equal")
        axes[r, 2].set_title(f"error / mm  (rmse {plan['rmse']:.3f}, max {plan['max_err']:.2f})")
        fig.colorbar(im, ax=axes[r, 2], shrink=0.8)
        for ax in axes[r, :3]:                                       # 只画目标附近那一带(仿真的是整块基板)
            ax.set_ylim(*S["band"])
        jy, ix = section_point(T)
        ax = axes[r, 3]
        ax.plot(S["fx"], T[jy], "k--", lw=1.1, label="target, along x")
        ax.plot(S["fx"], h[jy], "tab:red", lw=1.2, label="plan, along x")
        ax.plot(S["fy"] - S["fy"][jy] + S["fx"][ix], T[:, ix], "--", color="0.5", lw=1.1, label="target, along y (shifted)")
        ax.plot(S["fy"] - S["fy"][jy] + S["fx"][ix], h[:, ix], "tab:blue", lw=1.2, label="plan, along y (shifted)")
        ax.set_xlim(S["fx"][0], S["fx"][-1])
        ax.set_title(f"sections through ({S['fx'][ix]:.0f}, {S['fy'][jy]:.0f}) mm"); ax.set_xlabel("mm"); ax.set_ylabel("height / mm")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        P, v = plan["knots"], plan["knot_v"]
        lc = LineCollection(np.stack((P[:-1], P[1:]), axis=1), cmap="magma", norm=plt.Normalize(0, pl.v_min), linewidths=0.9)
        lc.set_array(0.5 * (v[:-1] + v[1:]))
        ax = axes[r, 4]
        ax.add_collection(lc)
        ax.contour(S["fx"], S["fy"], T, levels=[0.02 * T.max()], colors="0.6", linewidths=0.6)
        jj, ii = np.nonzero(T > 0.02 * T.max())                      # 只画目标附近, 进出的直线画到图边为止
        ax.set_xlim(max(ext[0], S["fx"][ii.min()] - 12.0), min(ext[1], S["fx"][ii.max()] + 12.0))
        ax.set_ylim(max(ext[2], S["fy"][jj.min()] - 12.0), min(ext[3], S["fy"][jj.max()] + 12.0))
        ax.set_aspect("equal")
        ax.set_title(f"trajectory, mm/s (tip <= {plan['tip_accel_max']:.2f} m/s2)", fontsize=10)
        fig.colorbar(lc, ax=ax, shrink=0.8)
        for ax in (axes[r, 0], axes[r, 1], axes[r, 2], axes[r, 4]):
            ax.set_xlabel("x / mm"); ax.set_ylabel("y / mm")
    fig.tight_layout()
    out = _os.path.join(OUT, f"{file_name}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out

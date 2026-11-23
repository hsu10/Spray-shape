"""
核对快速沉积模型(--core 时运行):
  single_track_table  单道匀速直线的截面(峰高、半高宽、截面积): 模型 vs 实测(项目里记录的单道实验)
  check_against_core  一个小目标的方案开头一段, 分别交给快速模型和三维主仿真 simulationCore_3d.simulation_start_3d,
                      在同一网格上比较。主仿真里没有辨识出的入射角效率, 所以这里快速模型也不用它, 比的是两边共有的部分。
"""
from __future__ import annotations

import time
import types

import numpy as np

import creat_geometry
import cs_process
from cs_process import STEP_TIME_S
from plan3d_deposit import TILT_MAX, Sim3D
from plan3d_io import robot_trajectory


def single_track_table(pl):
    """打印: 快速模型里一条匀速直线轨道的稳态截面 vs 实测(AP1, 喷距和规划一致, 两种送粉率)。"""
    def track(speed, length=30.0):
        g = pl.grid
        sim = Sim3D(pl.p, np.arange(0, length + 20 + g / 2, g), np.arange(0, 20 + g / 2, g), angle_table=pl.angle_table)
        xs = np.arange(10.0, 10.0 + length, speed * STEP_TIME_S)
        sim.run(np.column_stack((xs, np.full(xs.size, 10.0))))
        prof = sim.h[:, np.argmin(np.abs(sim.x - (10 + length / 2)))]
        half = sim.y[prof > prof.max() / 2]
        return float(prof.max()), float(half.max() - half.min()), float(prof.sum() * g)

    rows = [r for r in cs_process._rows(cs_process.PEAK_CSV) if r["ap"] == "AP1" and float(r["nozzle_distance"]) == pl.standoff]
    print(f"单道截面: Parameter_3d.ini 的模型(送粉率 {pl.p.rpm_n * 60:g}/min) vs 实测(AP1, 喷距 {pl.standoff:g} mm)")
    print(f"  {'v mm/s':>7} | {'模型':<28} | 实测 Cu 低/高送粉          | 实测 316L 低/高送粉")
    for v in cs_process.experiments()["speeds"]:
        pk, w, ar = track(v)
        cells = []
        for mat in ("cu", "fe"):
            m = sorted((float(r["peak_meas"]), float(r["width50_meas"]), float(r["area_meas"]))
                       for r in rows if r["material_fit"] == mat and float(r["velocity"]) == v)
            cells.append(" / ".join(f"{a:.3f} {b:.2f} {c:.3f}" for a, b, c in m))
        print(f"  {v:>7g} | 峰 {pk:.3f} 宽 {w:.2f} 面积 {ar:.3f}   | {cells[0]} | {cells[1]}")
    print("  (每组三个数: 峰高 mm, 半高宽 mm, 截面积 mm2)")


def run_core(pl, pts, x_range, y_range, grid):
    """把轨迹交给主仿真 simulationCore_3d.simulation_start_3d(原样调用)。返回 (x 轴, y 轴, 沉积高度图, 每点耗时)。"""
    import simulationCore_3d
    simulationCore_3d.ic.disable()
    p = cs_process.params_3d(pl.feed_rpm)
    p.geometry_name = "plane"
    p.bound[0], p.bound[1], p.bound[3], p.bound[4] = x_range[0], x_range[1], y_range[0], y_range[1]
    p.bound[2] = p.bound[5] = grid
    geo = creat_geometry.substrat_geometry(p)
    if not np.isclose(float(np.max(geo.m_mesh)), pl.plate_z):
        raise ValueError("plane 几何的上表面高度和基板不一致")
    s = simulationCore_3d.simulation_3d(p, types.SimpleNamespace(trajectory=robot_trajectory(pl, pts)), geo)
    t0 = time.time()
    with np.errstate(all="ignore"):
        s.simulation_start_3d()
    return s.x_mesh[0], s.y_mesh[:, 0], s.m_mesh - s.m_origin, (time.time() - t0) / max(len(pts), 1)


def check_against_core(pl):
    """小目标(14 x 10 mm 抛物面, 高 1 mm)的方案开头 700 个点: 快速模型(Sim3D, 不用入射角效率表) vs 三维主仿真。"""
    x0, x1, y0, y1 = pl.plate
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    plan = pl.plan(lambda X, Y: 1.0 * np.clip(1 - ((X - xc) / 7) ** 2 - ((Y - yc) / 5) ** 2, 0, None))
    S, pts = plan["S"], plan["pts"]
    yr = S["band"]
    near = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= yr[0]) & (pts[:, 1] <= yr[1])
    pts = pts[near][:700]                                            # 整个方案对主仿真来说太长: 只取目标附近的开头一段
    pad = np.ceil(pl.R0 + 2.0)                                       # 网格盖住每个点的整个喷斑(只在基板边上截断)
    yr = (max(y0, pts[:, 1].min() - pad), min(y1, pts[:, 1].max() + pad))
    print(f"和三维主仿真核对: 小目标(14x10 mm 抛物面, 高 1 mm)的方案开头 {len(pts)} 个轨迹点")
    for grid in (0.25, 0.2):
        xa, ya, dep, dt = run_core(pl, pts, (S["fx"][0], S["fx"][-1]), yr, grid)
        fast = Sim3D(pl.p, xa, ya, tilt_max=TILT_MAX if pl.tilt else 0.0)
        fast.run(pts[:, :2], rise=pts[:, 3] if pts.shape[1] > 3 else None,     # 喷嘴高度和方向和交给主仿真的一样
                 axis=pts[:, 4:7] if pts.shape[1] >= 7 else None)
        bad = ~np.isfinite(dep)
        d = np.where(bad, np.nan, dep)
        print(f"  网格 {grid} mm: 主仿真每点 {dt * 1e3:.0f} ms, NaN 网格点 {int(bad.sum())}/{dep.size}; "
              f"主仿真最高 {np.nanmax(d):.3f} mm, 快速模型最高 {fast.h.max():.3f} mm; "
              f"两者 rmse {np.sqrt(np.nanmean((d - fast.h) ** 2)):.4f} mm, 最大差 {np.nanmax(np.abs(d - fast.h)):.3f} mm; "
              f"体积 主仿真 {np.nansum(d) * grid ** 2:.1f} / 快速 {fast.h.sum() * grid ** 2:.1f} mm3")

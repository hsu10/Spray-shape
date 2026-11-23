"""
三维喷涂过程动画: 用 cs_plan3d 规划, 然后按轨迹把涂层一点点长出来。

每一帧 = 相同长度的一段喷涂时间。
左:   涂层的三维表面(高度方向放大了, 见图上的说明)。
右上: 俯视高度图, 白线是这一帧里喷嘴走过的路径, 圆圈是喷斑范围。
右下: 过目标主体(轮廓里离边最远的点)、沿 x 方向的截面, 虚线是目标。

运行:  python shape_control/plan3d/cs_plan3d_animate.py                  # 默认做第一个示例
       python shape_control/plan3d/cs_plan3d_animate.py two_bumps berlin_bear
       python shape_control/plan3d/cs_plan3d_animate.py --stl ../stl_file/my_part.stl   # 自己的 STL, 选项同 cs_plan3d.py
输出:  outputs/plan3d_anim_<目标名>.gif
"""
from __future__ import annotations

import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.dirname(_HERE)]       # 本文件夹(规划模块) + 上一层(_paths, cs_process)
from _paths import OUT

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from cs_plan3d import add_arguments, output_tag, planner_from_args, targets_from_args
from cs_process import STEP_TIME_S
from plan3d_io import section_point

FRAMES = 110       # 喷涂过程分成多少帧
HOLD = 20          # 结尾停留帧数
FPS = 10
DRAW = 300         # 画图时高度图沿长边最多取这么多个点


def view_rows(plan):
    """画哪几行: 目标附近(仿真的是整块基板, 只画目标那一带)。"""
    S = plan["S"]
    lo, hi = S["band"]
    return (S["fy"] >= lo - 1e-9) & (S["fy"] <= hi + 1e-9)


def record(planner, plan):
    """按轨迹逐点执行, 每隔相同点数存一次高度图。"""
    S, pts = plan["S"], plan["pts"]
    DOWN, rows = plan["down"], view_rows(plan)
    sim = planner.make_sim(S)
    cuts = np.linspace(0, len(pts), FRAMES + 1).astype(int)
    frames = []
    for a, b in zip(cuts[:-1], cuts[1:]):                            # 喷嘴高度和方向照方案里的
        sim.run(pts[a:b, :2], rise=pts[a:b, 3], axis=pts[a:b, 4:7] if pts.shape[1] >= 7 else None)
        frames.append(dict(a=int(a), b=int(b), h=sim.h[rows][::DOWN, ::DOWN].astype(np.float32)))
    return frames


def animate(planner, name, plan, tag=""):
    """plan = planner.plan(...) 的结果; 动画存成 outputs/plan3d_anim_<name><tag>.gif。"""
    DOWN = plan["down"] = max(2, int(np.ceil(max(plan["S"]["fx"].size, plan["S"]["fy"].size) / DRAW)))
    frames = record(planner, plan)
    rows = view_rows(plan)
    S, pts, T = plan["S"], plan["pts"], plan["S"]["T_fine"][rows]
    x, y = S["fx"][::DOWN], S["fy"][rows][::DOWN]
    X, Y = np.meshgrid(x, y)
    Td = T[::DOWN, ::DOWN]
    jy, ix = section_point(Td)
    zmax = 1.15 * max(T.max(), plan["h"][rows].max())
    ext = [x[0], x[-1], y[0], y[-1]]
    zoom = 0.3 * (x[-1] - x[0]) / zmax                    # 三维图里高度方向的放大倍数

    fig = plt.figure(figsize=(12.5, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    axt = fig.add_subplot(gs[0, 1])
    axs = fig.add_subplot(gs[1, 1])
    nozzle = "nozzle follows the surface" if planner.tilt else "vertical nozzle"
    fig.suptitle(f"{name}: one optimised nozzle trajectory (powder always on), {nozzle}, tip accel <= {plan['tip_accel_max']:.2f} m/s2, "
                 f"{plan['spray_time']:.1f} s on the plate (feed {planner.p.rpm_n * 60:g}/min)", fontsize=11)

    img = axt.imshow(frames[0]["h"] * 0, origin="lower", extent=ext, vmin=0, vmax=zmax, cmap="viridis", aspect="equal")
    fig.colorbar(img, ax=axt, shrink=0.85, label="height / mm")
    axt.contour(X, Y, Td, levels=[0.02 * T.max()], colors="w", linewidths=0.7, linestyles="--")
    path, = axt.plot([], [], ".", color="w", ms=1.5)
    spot = plt.Circle((x[0], y[0]), planner.R0, fill=False, color="tab:orange", lw=1.3, visible=False)
    axt.add_patch(spot)
    axt.axhline(y[jy], color="w", lw=0.5, alpha=0.5)
    axt.set_xlim(ext[0], ext[1]); axt.set_ylim(ext[2], ext[3])
    axt.set_xlabel("x / mm"); axt.set_ylabel("y / mm")
    info = axt.set_title("", loc="left", fontsize=9.5, family="monospace")

    axs.plot(x, Td[jy], "k--", lw=1.2, label="target")
    sec, = axs.plot(x, 0 * x, color="tab:red", lw=1.4, label="coating")
    axs.set_xlim(x[0], x[-1]); axs.set_ylim(-0.03 * zmax, zmax)
    axs.set_xlabel("x / mm"); axs.set_ylabel("height / mm")
    axs.set_title(f"section along x at y = {y[jy]:.1f} mm", fontsize=9.5)
    axs.legend(fontsize=8, loc="upper right"); axs.grid(alpha=0.3)

    def draw(f):
        running = f < len(frames)
        fr = frames[min(f, len(frames) - 1)]
        ax3.clear()
        ax3.plot_surface(X, Y, fr["h"], cmap="viridis", vmin=0, vmax=zmax, rstride=2, cstride=2,
                         linewidth=0, antialiased=False)
        ax3.set_zlim(0, zmax); ax3.set_box_aspect((x[-1] - x[0], y[-1] - y[0], 0.3 * (x[-1] - x[0])))
        ax3.view_init(elev=32, azim=-58)
        ax3.set_xlabel("x / mm"); ax3.set_ylabel("y / mm"); ax3.set_zlabel("height / mm")
        ax3.set_title(f"coating surface (height exaggerated about {zoom:.0f}x)", fontsize=9.5)
        img.set_data(fr["h"])
        sec.set_ydata(fr["h"][jy])
        chunk = pts[fr["a"]:fr["b"]]
        if running and len(chunk):
            path.set_data(chunk[:, 0], chunk[:, 1])
            spot.center = (chunk[-1, 0], chunk[-1, 1]); spot.set_visible(True)
            v = np.hypot(*np.diff(chunk[:, :2], axis=0).T) / STEP_TIME_S            # 相邻两个 1 ms 点之间的走速
            info.set_text(f"t = {fr['b'] * STEP_TIME_S:5.2f} s\nspeed {np.median(v):4.0f} mm/s")
        else:
            path.set_data([], []); spot.set_visible(False)
            info.set_text(f"finished: {plan['spray_time']:.1f} s\nrmse = {plan['rmse']:.3f} mm")
        return ()

    anim = FuncAnimation(fig, draw, frames=len(frames) + HOLD, blit=False)
    out = _os.path.join(OUT, f"plan3d_anim_{name}{tag}.gif")
    anim.save(out, writer=PillowWriter(fps=FPS), dpi=80)
    plt.close(fig)
    return out, plan


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="三维喷涂过程动画(先规划, 再按轨迹把涂层一点点长出来)。")
    add_arguments(ap)
    args = ap.parse_args()
    planner = planner_from_args(args)
    targets, _ = targets_from_args(planner, args)
    if not args.stl and not args.names:                              # 什么都没指定: 只做第一个默认示例
        targets = dict([next(iter(targets.items()))])
    for name, fn in targets.items():
        plan = planner.plan(fn)
        out, _ = animate(planner, name, plan, output_tag(args))
        print(f"{name}: {len(plan['pts'])} points, rmse {plan['rmse']:.3f} mm -> {out}  ({_os.path.getsize(out) / 1e6:.1f} MB)", flush=True)

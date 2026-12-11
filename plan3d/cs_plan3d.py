"""
三维冷喷涂直接规划: 目标形状(高度图 T(x, y), 来自公式或 STL) -> 一条喷嘴轨迹(位置、走速、喷嘴高度和喷头方向)。

做法是运动规划: 轨迹本身是优化变量, 在机械臂加速度约束下让仿真出的涂层尽量接近目标, 一次求出一条轨迹。
  plan3d_route    从形状生成初始路线(平行笔画, 方向由形状定)
  plan3d_motion   轨迹优化(B 样条轨迹, 增广拉格朗日 + L-BFGS-B, 用仿真结果校正模型)
  plan3d_deposit  沉积模型(逐点的 numpy 版 / 成批的 GPU 版 / 优化用的线性 FFT 模型)
  plan3d_io       示例形状、STL 读取、存轨迹和路线表、出图
  plan3d_check    和三维主仿真核对(--core)
参数和实验数据由 cs_process.py 读取或给出(那里写了来源); 机械臂加速度、走速上限、笔画间距是使用者给定的。

运行:  python shape_control/plan3d/cs_plan3d.py                    # 规划默认的几个示例
       python shape_control/plan3d/cs_plan3d.py berlin_bear        # 只规划指定的示例
       python shape_control/plan3d/cs_plan3d.py --stl part.stl     # 自己的 STL; 可加 --rot-x -90 --size 90 --height 3 做成浮雕
       python shape_control/plan3d/cs_plan3d.py --core             # 另外和三维主仿真核对
"""
from __future__ import annotations

import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.dirname(_HERE)]       # 本文件夹(规划模块) + 上一层(_paths, cs_process)
from _paths import START_DIR

import argparse
import time

import numpy as np

import creat_geometry
import cs_process
from cs_process import STEP_TIME_S
from plan3d_deposit import TILT_MAX, Sim3D, gpu_available, make_sim
from plan3d_io import DEFAULT_DEMOS, demo_targets, figure, robot_trajectory, save, target_from_stl
from plan3d_motion import extra_motion, plan_motion

INIT_PATH_SHARE = 0.8   # 初始路线解走速时, 路径可用的加速度占喷嘴端点上限的份额(其余留给喷嘴抬高和转喷头)


class Planner3D:
    def __init__(self, feed_rpm=None, track_step=None, tilt=True, backend="auto", batch=16, a_max=None, v_top=None,
                 solve_grid=0.5, margin=2.0, edge_weight=True, start="auto", layers=None):
        """
        feed_rpm   : 送粉率 1/min; None = Parameter_3d.ini 里的值
        track_step : 初始路线的笔画间距 mm; None = cs_process.TRACK_STEP_MM(使用者定的 2 mm)
        tilt       : True(默认) = 喷头跟随涂层表面法向(最大倾斜 TILT_MAX); False = 喷嘴竖直。喷嘴都随涂层抬高, 保持喷距。
        backend    : 快速沉积模型: "auto"(默认, 有 CUDA GPU 就用 PyTorch 成批算) / "torch" / "numpy"(逐点)
        batch      : PyTorch 版一批算多少个 1 ms 点
        a_max      : 喷嘴端点加速度上限 m/s2; None = cs_process.ROBOT_ACCEL_MAX_M_S2(使用者给定)
        v_top      : 喷头(喷嘴端点)和喷涂点的速度上限 mm/s; None = cs_process.ROBOT_SPEED_MAX_MM_S(使用者给定)
        solve_grid : 优化时评价误差的网格 mm(仿真用 Parameter_3d.ini 的网格)
        margin     : 评价误差的范围比目标外沿多出的余量 mm(另加一个喷斑半径)
        edge_weight: 加权最小二乘(默认): 目标里喷不出来的竖直墙附近误差权重降低(见 plan3d_motion.edge_weights)
        start      : 起点(初始路线): "auto"(默认, 平行笔画和一圈圈都试, 取线性模型误差小的) / "rings"(只用一圈圈沿轮廓走)
                     / "passes"(只用平行笔画, 两个方向里取)
        layers     : 错位叠加层数; None(默认) = 按推进前沿瞬态坡度 <= 45° 自动决定(见 plan3d_motion.choose_layers)
        """
        if start not in ("auto", "rings", "passes"):
            raise ValueError(f"start 只能是 auto / rings / passes, 不是 {start!r}")
        if layers is not None and int(layers) < 1:
            raise ValueError(f"layers 必须 >= 1, 不是 {layers!r}")
        self.start = start
        self.layers = None if layers is None else int(layers)
        exp = cs_process.experiments()
        self.feed_rpm = feed_rpm
        self.p = cs_process.params_3d(feed_rpm)
        self.track_step = float(cs_process.TRACK_STEP_MM if track_step is None else track_step)
        self.v_min, self.v_max = float(min(exp["speeds"])), float(max(exp["speeds"]))   # 实验做过的走速范围, 只用于统计
        self.tilt, self.backend, self.batch = bool(tilt), backend, int(batch)
        self.a_total = float(cs_process.ROBOT_ACCEL_MAX_M_S2 if a_max is None else a_max)
        self.a_max = INIT_PATH_SHARE * self.a_total
        self.v_top = float(cs_process.ROBOT_SPEED_MAX_MM_S if v_top is None else v_top)
        self.solve_grid, self.margin, self.edge_weight = float(solve_grid), float(margin), bool(edge_weight)
        self.material = cs_process.powder_material_3d()
        self.angle_table = cs_process.angle_efficiency(self.material)
        self.grid = float(self.p.bound[2])
        geo = creat_geometry.substrat_geometry(self.p)               # 基板: 范围和上表面高度都读自几何
        self.plate = (float(geo.x_mesh.min()), float(geo.x_mesh.max()), float(geo.y_mesh.min()), float(geo.y_mesh.max()))
        self.plate_z = float(np.max(geo.m_mesh))
        probe = Sim3D(self.p, np.arange(-8, 8 + self.grid / 2, self.grid), np.arange(-8, 8 + self.grid / 2, self.grid))
        self.standoff, self.R0, self.s0 = probe.standoff, probe.R0, probe.s0
        xx, yy = np.meshgrid(probe.x, probe.y)
        self.Q = float(probe.flat(xx ** 2 + yy ** 2).sum() * self.grid ** 2 / STEP_TIME_S)   # 平基板沉积体积流量 mm3/s

    def make_sim(self, S):
        """快速沉积模型(按 backend 选 numpy 或 PyTorch 版), 网格是 S 的仿真网格。"""
        return make_sim(self.p, S["fx"], S["fy"], self.angle_table, TILT_MAX if self.tilt else 0.0, self.backend, self.batch)

    def setup(self, target_fn):
        """
        网格和目标: 仿真网格 fx, fy(整块基板)、求解网格 cx, cy(仿真网格每 k 个取一个)、目标高度 T(求解网格)和
        T_fine(仿真网格)、评价误差的范围 band(沿 y 是目标外扩一个喷斑半径加 margin + 1 mm, 沿 x 是整块基板)。
        """
        x0, x1, y0, y1 = self.plate
        gx, gy = np.arange(x0, x1 + 1e-9, self.solve_grid), np.arange(y0, y1 + 1e-9, self.solve_grid)
        T = target_fn(*np.meshgrid(gx, gy))
        if T.max() <= 0:
            raise ValueError("目标在基板范围内全为 0")
        by = gy[(T > 0.02 * T.max()).any(axis=1)]
        pad = self.R0 + self.margin + 1.0
        snap = lambda v: y0 + np.round((v - y0) / self.solve_grid) * self.solve_grid
        band = (float(max(y0, snap(by.min() - pad))), float(min(y1, snap(by.max() + pad))))
        k = int(round(self.solve_grid / self.grid))
        fx, fy = np.arange(x0, x1 + self.grid / 2, self.grid), np.arange(y0, y1 + self.grid / 2, self.grid)
        cx, cy = fx[::k], fy[::k]
        return dict(fx=fx, fy=fy, cx=cx, cy=cy, k=k, band=band,
                    T=target_fn(*np.meshgrid(cx, cy)), T_fine=target_fn(*np.meshgrid(fx, fy)))

    def plan(self, target_fn):
        """规划一个目标。返回方案 dict: 轨迹 pts (N,7: x, y, 层, 喷嘴抬高, 喷流方向)、仿真高度 h、rmse 和各项统计。"""
        S = self.setup(target_fn)
        plan = plan_motion(self, S, self.make_sim(S))
        plan.update(self.metrics(plan))
        return plan

    def metrics(self, plan):
        """统计, 都直接从 1 ms 轨迹算: 误差、走速、喷头速度、加速度(路径和喷嘴端点)、喷嘴抬高和倾斜、体积、落在目标外的比例。"""
        S, pts = plan["S"], plan["pts"]
        T, h = S["T"], plan["h"][::S["k"], ::S["k"]]
        v = np.hypot(*np.diff(pts[:, :2], axis=0).T) / STEP_TIME_S
        acc = lambda X: np.linalg.norm(np.diff(X, 2, axis=0), axis=1) / STEP_TIME_S ** 2 / 1000.0   # m/s2
        tip = robot_trajectory(self, pts)[:3].T
        a_path, a_tip = acc(pts[:, :2]), acc(tip)
        v_tip = np.linalg.norm(np.diff(tip, axis=0), axis=1) / STEP_TIME_S
        A = pts[:, 4:7] if pts.shape[1] >= 7 else None
        slow, off, cell = v < 5.0, S["T_fine"] <= 0.02 * S["T_fine"].max(), self.grid ** 2
        return dict(max_err=float(np.abs(h - T).max()), height=float(T.max()), spray_time=float(len(pts) * STEP_TIME_S),
                    v_used=(float(v.min()), float(v.max())), v_median=float(np.median(v)), stops=int(np.sum(slow[1:] & ~slow[:-1])),
                    tip_speed_max=float(v_tip.max()),
                    off_window=float(np.mean((v < self.v_min) | (v > self.v_max))),
                    accel_max=float(a_path.max()), tip_accel_max=float(a_tip.max()), tip_accel_p99=float(np.percentile(a_tip, 99)),
                    extra_accel_max=float(acc(extra_motion(self.standoff, pts[:, 3], A)).max()), z_rise_max=float(pts[:, 3].max()),
                    tilt_max=float(np.degrees(np.arccos(np.clip(-A[:, 2], -1.0, 1.0))).max()) if A is not None else 0.0,
                    volume_target=float(S["T_fine"].sum() * cell), volume_sim=float(plan["h"].sum() * cell),
                    outside=float(plan["h"][off].sum() / plan["h"].sum()))


# -------------------------------------------------------------------- 命令行
def add_arguments(ap):
    ap.add_argument("names", nargs="*", help="只规划这几个自带示例(例如 berlin_bear); 不给就规划默认的几个")
    ap.add_argument("--stl", help="目标形状的 STL 文件(单位 mm, z 朝上); 目标高度 = 顶面到最低点的距离")
    ap.add_argument("--at", nargs=2, type=float, metavar=("X", "Y"), help="把 STL 的 xy 包围盒中心放到基板上的这个位置 mm")
    ap.add_argument("--base-z", type=float, help="STL 坐标里基板上表面的 z; 默认 = STL 的最低点")
    ap.add_argument("--rot-x", type=float, default=0.0, help="STL 先绕 x 轴转这么多度(例如 -90: 把立着的模型放倒、正面朝上)")
    ap.add_argument("--rot-y", type=float, default=0.0, help="STL 绕 y 轴转这么多度(在 --rot-x 之后)")
    ap.add_argument("--rot-z", type=float, default=0.0, help="STL 绕 z 轴转这么多度(在 --rot-y 之后)")
    ap.add_argument("--size", type=float, help="转完后等比缩放, 让 xy 两边里大的那边等于这么多 mm")
    ap.add_argument("--height", type=float, help="只压缩高度, 让目标最高等于这么多 mm(把模型做成浮雕)")
    ap.add_argument("--name", help="输出文件名里用的目标名; 默认 = STL 文件名")
    ap.add_argument("--feed", type=float, help="送粉率 1/min; 不给 = Parameter_3d.ini 里的值。输出文件名带 _feed<值>")
    ap.add_argument("--vertical", action="store_true", help="喷嘴竖直(默认喷头跟随表面法向); 输出文件名带 _vertical")
    ap.add_argument("--track-step", type=float, help="初始路线的笔画间距 mm; 不给 = 2 mm(使用者定的)")
    ap.add_argument("--backend", choices=("auto", "numpy", "torch"), default="auto",
                    help="快速沉积模型: auto(默认) = 有 CUDA GPU 就用 PyTorch 成批算; numpy = 逐点算")
    ap.add_argument("--batch", type=int, default=16, help="PyTorch 版一批算多少个 1 ms 点(默认 16)")
    ap.add_argument("--no-edge-weight", action="store_true", help="不加权: 竖直墙附近的误差和别处一样算(默认墙边权重降低)")
    ap.add_argument("--start", choices=("auto", "rings", "passes"), default="auto",
                    help="起点: auto(默认, 都试, 取线性模型误差小的) / rings(一圈圈沿轮廓走, 墙边不掉头) / passes(平行笔画)")
    ap.add_argument("--layers", type=int, help="错位叠加层数; 不给 = 按推进前沿单层临界高度(45°)自动决定; 文件名带 _L<层数>")


def planner_from_args(args):
    return Planner3D(feed_rpm=args.feed, track_step=args.track_step, tilt=not args.vertical, backend=args.backend, batch=args.batch,
                     edge_weight=not args.no_edge_weight, start=args.start, layers=args.layers)


def output_tag(args):
    """输出文件名的后缀: 默认设置不带后缀。"""
    return (("_vertical" if args.vertical else "") + ("" if args.feed is None else f"_feed{args.feed:g}")
            + ("_noweight" if args.no_edge_weight else "") + ("" if args.start == "auto" else f"_{args.start}")
            + ("" if args.layers is None else f"_L{args.layers}"))


def targets_from_args(pl, args):
    """命令行 -> ({目标名: 目标函数}, 总图文件名)。用 STL 时打印读到了什么。"""
    tag = output_tag(args)
    if args.stl:
        path = _os.path.join(START_DIR, args.stl)
        name = (args.name or _os.path.splitext(_os.path.basename(path))[0]).replace(" ", "_")
        fn, i = target_from_stl(pl, path, at=args.at, base_z=args.base_z, rotate=(args.rot_x, args.rot_y, args.rot_z),
                                size=args.size, height=args.height)
        print(f"STL {_os.path.basename(path)}: {i['faces']} 个三角形, 尺寸 {i['size'][0]:.1f} x {i['size'][1]:.1f} x {i['size'][2]:.1f} mm; "
              f"{i['placed']}; 在基板上占 x {i['box'][0]:.1f}..{i['box'][1]:.1f}, y {i['box'][2]:.1f}..{i['box'][3]:.1f} mm")
        print(f"  目标最高 {i['height']:.2f} mm, 高度图体积 {i['volume_map']:.0f} mm3"
              + ("" if not i["overfill"] else f"; 注意: 比 STL 实体多 {i['overfill'] * 100:.0f}%(悬垂、空腔被当成了实心)"))
        return {name: fn}, f"plan3d_{name}_overview{tag}"
    demos = demo_targets(pl.plate)
    for name in args.names:
        if name not in demos:
            raise SystemExit(f"未知目标 {name}; 可选: {', '.join(demos)}")
    names = args.names or DEFAULT_DEMOS
    return {name: demos[name] for name in names}, (f"plan3d_{'_'.join(args.names)}_overview" if args.names else "plan3d_demo") + tag


def print_settings(pl):
    p = pl.p
    print(f"三维参数(Parameter_3d.ini): nozzle_r={p.nozzle_r:g} mm, displacement_angle={p.displacement_angle:g} rad, "
          f"k_2={p.modell_k_2:g}, a={p.modell_a:g}, 送粉率={p.rpm_n * 60:g}/min, volumen={p.volumen:g}")
    print(f"基板 x {pl.plate[0]:g}-{pl.plate[1]:g}, y {pl.plate[2]:g}-{pl.plate[3]:g} mm, 喷距 {pl.standoff:g} mm, 仿真网格 {pl.grid:g} mm; "
          f"喷斑半径 {pl.R0:.2f} mm, 沉积体积流量 {pl.Q:.1f} mm3/s")
    print(f"机械臂(使用者给定): 喷嘴端点加速度 <= {pl.a_total:g} m/s2, 喷头和喷涂点速度 <= {pl.v_top:g} mm/s; "
          f"初始路线笔画间距 {pl.track_step:g} mm; "
          + (f"喷头跟随涂层表面法向(最大倾斜 {TILT_MAX:g}°)" if pl.tilt else "喷嘴竖直") + ", 喷嘴随涂层抬高、保持喷距")
    print(f"入射角效率(粉末 {pl.material}, 各喷射角单独辨识的参数; 最后一点外推到 0): "
          + ", ".join(f"{g:g}° {v:.2f}" for g, v in zip(*pl.angle_table)))
    gpu = pl.backend == "torch" or (pl.backend == "auto" and gpu_available())
    print("快速沉积模型: " + (f"PyTorch GPU, 每 {pl.batch} 个 1 ms 点一批" if gpu else "numpy, 逐点") + "\n")


def main():
    ap = argparse.ArgumentParser(description="三维冷喷涂直接规划(运动规划)。不带 --stl 时规划自带的示例目标。")
    add_arguments(ap)
    ap.add_argument("--core", action="store_true", help="另外核对快速模型: 单道截面 vs 实测, 一小段轨迹 vs 三维主仿真(较慢)")
    args = ap.parse_args()
    pl = planner_from_args(args)
    print_settings(pl)
    if args.core:
        from plan3d_check import check_against_core, single_track_table
        single_track_table(pl)
        check_against_core(pl)
        print()
    targets, fig_name = targets_from_args(pl, args)
    tag = output_tag(args)
    plans = {}
    print(f"{'target':<20}{'rmse':>7}{'max err':>9}{'height':>8}{'time s':>8}{'v mm/s':>10}{'tip v':>7}{'tip accel':>11}"
          f"{'volume sim/target':>19}{'off target':>12}{'plan s':>8}")
    for name, fn in targets.items():
        t0 = time.time()
        plan = pl.plan(fn)
        plans[name] = plan
        save(pl, name + tag, plan)
        print(f"{name:<20}{plan['rmse']:>7.3f}{plan['max_err']:>9.2f}{plan['height']:>8.2f}{plan['spray_time']:>8.1f}"
              f"{plan['v_used'][0]:>5.0f}-{plan['v_used'][1]:<4.0f}{plan['tip_speed_max']:>7.0f}{plan['tip_accel_max']:>11.2f}"
              f"{plan['volume_sim']:>11.0f}/{plan['volume_target']:.0f}{plan['outside'] * 100:>11.0f}%{time.time() - t0:>8.1f}", flush=True)
    print("  (time s = 喷嘴在基板上的时间; v mm/s = 喷涂点走速范围; tip v = 喷头(喷嘴端点)的最高速度 mm/s, 上限 "
          f"{pl.v_top:g}; tip accel = 喷嘴端点的实际最大加速度 m/s2, 上限 {pl.a_total:g}; "
          "off target = 落在基板上的材料里, 落到目标范围之外的比例)\n")
    for name, plan in plans.items():
        if max(plan["tip_speed_max"], plan["v_used"][1]) > pl.v_top + 0.5:
            print(f"  注意: {name} 的速度超过上限 {pl.v_top:g} mm/s(喷头 {plan['tip_speed_max']:.0f}, "
                  f"喷涂点 {plan['v_used'][1]:.0f})")
    for name, plan in plans.items():
        cand = ", ".join(f"{key} 模型误差 {v:.3f}" for key, v in plan["starts"].items())
        print(f"  {name:<20}起点 = {plan['start']}(候选: {cand}); "
              f"各轮 rmse(第 0 轮是起点): {' '.join(f'{e:.3f}' for e in plan['history'])} mm")
        print(f"  {'':<20}基板上减速到 5 mm/s 以下 {plan['stops']} 次; 走速中位数 {plan['v_median']:.0f} mm/s; "
              f"喷嘴最多抬高 {plan['z_rise_max']:.2f} mm" + (f", 喷头最多倾斜 {plan['tilt_max']:.0f}°" if pl.tilt else "")
              + f"; 喷涂时间里 {plan['off_window'] * 100:.0f}% 的走速在实验做过的 {pl.v_min:g}-{pl.v_max:g} mm/s 之外")
    print("  沉积模型只用实验走速范围内的单道数据核对过; 范围外的沉积量是外推的。")
    print(f"\n[done] 图 -> {figure(pl, plans, fig_name)}")
    print(f"       每个目标: outputs/plan3d_<name>{tag}_traj.npy(1 ms 轨迹, 主仿真格式), _route.csv(每 10 ms 一行), .npz(高度图)")


if __name__ == "__main__":
    main()

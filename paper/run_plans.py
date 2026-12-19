"""
论文用的算例: 逐个规划, 把出图要用的全部结果存到 paper/data/。出图脚本 make_figures.py 只读这里, 不再规划。
规划代码(plan3d/、cs_process.py)原样调用, 这里不改任何算法和参数。

运行(在 cs_simulation/ 下):
  python shape_control/paper/run_plans.py                  # 全部算例(主算例 + 对比算例) + 沉积模型核对数据
  python shape_control/paper/run_plans.py tian_40x6x1      # 只跑指定算例(可写几个)
  python shape_control/paper/run_plans.py --list           # 列出算例
  python shape_control/paper/run_plans.py --model          # 只算沉积模型核对数据(单道截面、入射角效率)
  python shape_control/paper/run_plans.py --repeat 3       # 每个算例跑 3 次(GPU 结果每次略有不同), 第 2 次起存成 <名字>_r2 ...
  python shape_control/paper/run_plans.py --backend numpy  # 逐点仿真, 完全可复现(慢)

每个算例存两份: data/<名字>.npz(网格、目标、仿真高度、权重、1 ms 轨迹、喷嘴端点轨迹、B 样条节点、
各轮误差、起点候选的初始路线、只用初始路线时的仿真结果)和 data/<名字>.json(统计、设置、运行环境)。
"""
from __future__ import annotations

import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_SC = _os.path.dirname(_HERE)
_sys.path[:0] = [_os.path.join(_SC, "plan3d"), _SC]

import argparse
import contextlib
import datetime
import io
import json
import platform
import subprocess
import time

import numpy as np

import cs_plan3d                                                     # 先 import 它: 它把上一层的 _paths、cs_process 加进路径
import cs_process
from cs_process import STEP_TIME_S
from plan3d_deposit import Sim3D, gpu_available
from plan3d_io import demo_targets, robot_trajectory
from plan3d_motion import MARGIN, plan_motion, simulate, with_motion
from plan3d_route import initial_trajectory, pass_direction, principal_angle

DATA = _os.path.join(_HERE, "data")

# 名字 -> (示例形状, Planner3D 的设置)。主算例都用默认设置; 对比算例只改一个开关。
CASES = {
    "dome_30x20x3": ("dome_30x20x3", {}),
    "wedge_30x16x2.5": ("wedge_30x16x2.5", {}),
    "two_bumps": ("two_bumps", {}),
    "tian_40x6x1": ("tian_40x6x1", {}),
    "frustum_45x4": ("frustum_45x4", {}),
    "berlin_bear": ("berlin_bear", {}),
    # 对比算例
    "tian_40x6x1_noweight": ("tian_40x6x1", {"edge_weight": False}),   # 墙边不降权
    "tian_40x6x1_rings": ("tian_40x6x1", {"start": "rings"}),          # 只用一圈圈起点
    "tian_40x6x1_passes": ("tian_40x6x1", {"start": "passes"}),        # 只用平行笔画起点
    "frustum_45x4_L1": ("frustum_45x4", {"layers": 1}),                # 不分层
    "dome_30x20x3_vertical": ("dome_30x20x3", {"tilt": False}),        # 喷嘴竖直, 不跟随法向
}
# 送粉率对比: 主算例按实验做过的送粉率 5 和 7 /min 各规划一次(默认是 Parameter_3d.ini 的 4 /min)
MAIN = ("dome_30x20x3", "wedge_30x16x2.5", "two_bumps", "tian_40x6x1", "frustum_45x4", "berlin_bear")
for _f in (7, 5):
    for _n in MAIN:
        CASES[f"{_n}_f{_f}"] = (_n, {"feed_rpm": float(_f)})
# 送粉率和初始路线道距都取实验做过的范围之内: 5 /min, 1.5 mm(默认 2 mm 是使用者定的, 掉头少)
for _n in MAIN:
    CASES[f"{_n}_f5_s1.5"] = (_n, {"feed_rpm": 5.0, "track_step": 1.5})


def environment(backend):
    """运行环境: 日期、git 版本、规划代码有没有未提交的改动、后端、GPU。不记录本机路径。"""
    git = lambda *a: subprocess.run(["git", *a], cwd=_SC, capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", "plan3d/plan3d_route.py", "plan3d/plan3d_motion.py",
                "plan3d/plan3d_deposit.py", "plan3d/cs_plan3d.py", "plan3d/plan3d_io.py", "cs_process.py")
    gpu = None
    use_gpu = backend == "torch" or (backend == "auto" and gpu_available())
    if use_gpu:
        import torch
        gpu = torch.cuda.get_device_name(0)
    return dict(date=datetime.date.today().isoformat(), git_head=git("rev-parse", "--short", "HEAD"),
                planner_files_modified=bool(dirty), backend="torch" if use_gpu else "numpy", gpu=gpu,
                python=platform.python_version(), numpy=np.__version__)


def settings_text(pl):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cs_plan3d.print_settings(pl)
    return buf.getvalue().strip()


def start_candidates(pl, S, sim, plan):
    """和 plan_motion 里同样的起点候选(同样的参数), 只生成初始路线(不优化), 给出图用。返回 [(标签, 线性模型误差, xy)]。"""
    foot, W, layers = plan["foot"], plan["weights"], plan["layers"]
    thetas = []
    if pl.start in ("auto", "passes"):
        th_cross, th_turn = principal_angle(foot) + np.pi / 2, pass_direction(foot, pl.track_step)
        thetas.append(th_cross)
        if abs((th_turn - th_cross + np.pi / 2) % np.pi - np.pi / 2) > np.radians(1.0):
            thetas.append(th_turn)
    if pl.start in ("auto", "rings"):
        thetas.append(None)
    out = []
    for th, (label, err) in zip(thetas, plan["starts"].items()):
        pts0, _ = initial_trajectory(pl, S, sim.flat, foot, th, W, layers=layers, v_top=MARGIN * pl.v_top)
        out.append((label, float(err), pts0[:, :2]))
    return out


def baseline(pl, S, sim, plan):
    """
    只用初始路线(选中的起点, 几何路线 + 平基板上解的走速)、不做轨迹优化时的仿真结果, 作为对照。
    返回 (pts (N,7), 仿真高度, 统计)。
    """
    pts0, _ = initial_trajectory(pl, S, sim.flat, plan["foot"], plan["theta"], plan["weights"], layers=plan["layers"],
                                 v_top=MARGIN * pl.v_top)
    acc = np.zeros((len(pts0), 3))
    acc[1:-1, :2] = np.diff(pts0[:, :2], 2, axis=0) / STEP_TIME_S ** 2
    vel = np.zeros((len(pts0) - 1, 3))
    vel[:, :2] = np.diff(pts0[:, :2], axis=0) / STEP_TIME_S
    h, z, A = simulate(pl, sim, pts0, acc, vel)
    pts = with_motion(pts0, z, A)
    from plan3d_motion import band_rmse
    m = dict(rmse=band_rmse(S, h))
    m.update(pl.metrics(dict(S=S, pts=pts, h=h)))
    return pts, h, m


def run_case(name, backend, batch, suffix=""):
    demo, kw = CASES[name]
    pl = cs_plan3d.Planner3D(backend=backend, batch=batch, **kw)
    fn = demo_targets(pl.plate)[demo]
    t0 = time.time()
    S = pl.setup(fn)
    sim = pl.make_sim(S)
    plan = plan_motion(pl, S, sim)
    plan.update(pl.metrics(plan))
    t_plan = time.time() - t0
    cands = start_candidates(pl, S, sim, plan) if pl.start == "auto" else []
    b_pts, b_h, b_m = baseline(pl, S, sim, plan)
    tip = robot_trajectory(pl, plan["pts"])
    out = name + suffix
    arrays = dict(fx=S["fx"], fy=S["fy"], cx=S["cx"], cy=S["cy"], k=S["k"], band=np.array(S["band"]),
                  T=S["T"], T_fine=S["T_fine"].astype(np.float32), h=plan["h"].astype(np.float32),
                  weights=plan["weights"], pts=plan["pts"], tip=tip, knots=plan["knots"], knot_v=plan["knot_v"],
                  knot_t=plan["knot_t"], history=np.array(plan["history"]),
                  baseline_pts=b_pts, baseline_h=b_h.astype(np.float32), baseline_tip=robot_trajectory(pl, b_pts))
    for i, (label, err, xy) in enumerate(cands):
        arrays[f"cand{i}_xy"] = xy.astype(np.float32)
    np.savez_compressed(_os.path.join(DATA, out + ".npz"), **arrays)
    keys = ("rmse", "max_err", "height", "spray_time", "v_used", "v_median", "stops", "tip_speed_max", "off_window",
            "accel_max", "tip_accel_max", "tip_accel_p99", "extra_accel_max", "z_rise_max", "tilt_max", "volume_target",
            "volume_sim", "outside")
    info = dict(name=out, demo=demo, options=kw, plan_seconds=round(t_plan, 1),
                metrics={key: plan[key] for key in keys}, start=plan["start"], starts=plan["starts"],
                layers=plan["layers"], history=list(map(float, plan["history"])),
                candidates=[dict(label=l, model_rmse=e) for l, e, _ in cands],
                baseline_metrics={key: b_m[key] for key in keys},
                limits=dict(v_top_mm_s=pl.v_top, a_tip_m_s2=pl.a_total, margin=MARGIN, track_step_mm=pl.track_step,
                            tilt=pl.tilt, edge_weight=pl.edge_weight, start=pl.start),
                process=dict(standoff_mm=pl.standoff, spot_radius_mm=pl.R0, flow_mm3_s=pl.Q, material=pl.material,
                             plate=pl.plate, grid_mm=pl.grid, solve_grid_mm=pl.solve_grid,
                             v_experiments_mm_s=[pl.v_min, pl.v_max]),
                settings=settings_text(pl), environment=environment(backend))
    with open(_os.path.join(DATA, out + ".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    m = info["metrics"]
    print(f"{out:<26} rmse {m['rmse']:.4f}  max {m['max_err']:.3f}  time {m['spray_time']:.1f} s  "
          f"tip v {m['tip_speed_max']:.0f}  tip a {m['tip_accel_max']:.2f}  layers {plan['layers']}  start {plan['start']}  "
          f"| baseline rmse {b_m['rmse']:.4f} tip a {b_m['tip_accel_max']:.2f}  | {t_plan:.0f} s", flush=True)


def ap1_feeds(rows):
    """每条 AP1 实测单道当时的送粉率。PEAK_CSV 没有送粉率这一列, 但记了当时辨识用的二维仿真峰高 peak_sim;
    和 cs_process.verify_step_time 一样, 用未改动的二维主仿真按实验做过的每个送粉率各重跑一次, 取和 peak_sim
    对得上的那个。返回 {case_id: (送粉率 1/min, 相对误差, 另一档送粉率的相对误差)}。"""
    import creat_geometry, get_nozzle_trajectory, simulationCore_2d
    simulationCore_2d.ic.disable()
    out = {}
    for r in rows:
        v, dist, recorded = float(r["velocity"]), float(r["nozzle_distance"]), float(r["peak_sim"])
        errs = []
        for feed in cs_process.experiments()["feeds"]:
            p = cs_process.params_2d(r["material_fit"], feed)
            p.trajectory_form = "repeat"
            p.repeat_parameter = np.array([int(cs_process.steps_per_pass(p, v)), 0.0, dist, 0.0])
            p.bound = np.array([-12, 12, 0.05, 0, dist + 15, 0.05, 0, 1, 0.1], dtype=float)
            g = creat_geometry.substrat_geometry(p)
            sm = simulationCore_2d.simulation_2d(p, get_nozzle_trajectory.nozzle_trajectory(p, g), g)
            with contextlib.redirect_stdout(io.StringIO()):
                sm.simulation_start_simple()
            errs.append((abs(float(np.max(sm.substrat_deko[:, 1] - sm.substrat[:, 1])) - recorded) / recorded, feed))
        errs.sort()
        out[r["case_id"]] = (errs[0][1], errs[0][0], errs[1][0])
    return out


def model_tracks(pl, speeds, length=30.0):
    """快速模型里一条匀速直线轨道的稳态截面: 返回 (y, [截面], [(v, 峰高, 半高宽, 截面积)])。"""
    g = pl.grid
    prof_y, profs, rows = None, [], []
    for v in speeds:
        sim = Sim3D(pl.p, np.arange(0, length + 20 + g / 2, g), np.arange(0, 20 + g / 2, g), angle_table=pl.angle_table)
        xs = np.arange(10.0, 10.0 + length, v * STEP_TIME_S)
        sim.run(np.column_stack((xs, np.full(xs.size, 10.0))))
        prof = sim.h[:, np.argmin(np.abs(sim.x - (10 + length / 2)))]
        prof_y = sim.y - 10.0
        profs.append(prof)
        rows.append((v, float(prof.max()), fwhm(sim.y, prof), float(prof.sum() * g)))
    return prof_y, profs, rows


def fwhm(y, prof):
    """半高宽, 两侧在网格点之间线性插值(网格 0.5 mm, 不插值时宽度只能是 0.5 mm 的整数倍)。"""
    half = prof.max() / 2
    idx = np.flatnonzero(prof > half)
    i0, i1 = idx[0], idx[-1]
    left = y[i0 - 1] + (half - prof[i0 - 1]) / (prof[i0] - prof[i0 - 1]) * (y[i0] - y[i0 - 1])
    right = y[i1] + (prof[i1] - half) / (prof[i1] - prof[i1 + 1]) * (y[i1 + 1] - y[i1])
    return float(right - left)


def model_data():
    """沉积模型的核对数据: 单道匀速直线的稳态截面(快速模型) vs 实测峰高、半高宽、截面积; 入射角效率表。
    模型按规划用的送粉率(Parameter_3d.ini)算一次, 再按实验做过的每个送粉率各算一次, 和同送粉率的实测比。"""
    pl = cs_plan3d.Planner3D(backend="numpy")
    speeds = cs_process.experiments()["speeds"]
    feeds = cs_process.experiments()["feeds"]
    prof_y, profs, rows_model = model_tracks(pl, speeds)
    by_feed = {f: model_tracks(cs_plan3d.Planner3D(backend="numpy", feed_rpm=f), speeds)[2] for f in feeds}
    rows = [r for r in cs_process._rows(cs_process.PEAK_CSV)
            if r["ap"] == "AP1" and float(r["nozzle_distance"]) == pl.standoff]
    fd = ap1_feeds(rows)
    meas = [(r["material_fit"], r["case_id"], fd[r["case_id"]][0], float(r["velocity"]), float(r["peak_meas"]),
             float(r["width50_meas"]), float(r["area_meas"])) for r in rows]
    # 同材料、同送粉率、同走速: 模型相对实测的偏差 (模型 - 实测) / 实测
    dev = []
    for mat, cid, f, v, pk, w, ar in meas:
        mv = next(x for x in by_feed[f] if x[0] == v)
        dev.append(dict(material=mat, case_id=cid, feed_rpm=f, v=v, peak=(mv[1] - pk) / pk, width50=(mv[2] - w) / w,
                        area=(mv[3] - ar) / ar))
    ang = {m: cs_process.angle_efficiency(m) for m in ("cu", "fe")}
    r = np.linspace(0, pl.R0 * 1.05, 200)
    spot = Sim3D(pl.p, np.arange(-8, 8.01, pl.grid), np.arange(-8, 8.01, pl.grid)).flat(r ** 2) / STEP_TIME_S   # 喷嘴停住时 mm/s
    np.savez_compressed(_os.path.join(DATA, "model_validation.npz"), speeds=np.array(speeds), prof_y=prof_y,
                        profiles=np.array(profs), model=np.array(rows_model), feeds=np.array(feeds),
                        model_by_feed=np.array([by_feed[f] for f in feeds]),
                        meas_material=np.array([m[0] for m in meas]), meas_feed=np.array([m[2] for m in meas]),
                        meas=np.array([m[3:] for m in meas]),
                        ang_cu=np.array(ang["cu"]), ang_fe=np.array(ang["fe"]), spot_r=r, spot_rate=spot)
    with open(_os.path.join(DATA, "model_validation.json"), "w", encoding="utf-8") as f:
        json.dump(dict(material_3d=pl.material, feed_rpm=pl.p.rpm_n * 60.0, feeds_tested=feeds, standoff_mm=pl.standoff,
                       spot_radius_mm=pl.R0, flow_mm3_s=pl.Q,
                       track_model=[dict(v=a, peak=b, width50=c, area=d) for a, b, c, d in rows_model],
                       track_model_by_feed={f"{fe:g}": [dict(v=a, peak=b, width50=c, area=d) for a, b, c, d in by_feed[fe]]
                                            for fe in feeds},
                       measured_feed={k: dict(feed_rpm=a, match_error=b, other_feed_error=c) for k, (a, b, c) in fd.items()},
                       measured_feed_method="PEAK_CSV 没有送粉率列; 用二维主仿真按每个送粉率重跑, 取和记录的 peak_sim 对得上的那个",
                       deviation=dev, settings=settings_text(pl), environment=environment("numpy")),
                  f, ensure_ascii=False, indent=1)
    print("model_validation (feed %g): " % (pl.p.rpm_n * 60) +
          ", ".join(f"v {a:g}: peak {b:.3f} w50 {c:.2f} area {d:.3f}" for a, b, c, d in rows_model))
    for d in dev:
        print(f"  {d['material']} {d['case_id']:<10} feed {d['feed_rpm']:g} v {d['v']:g}: "
              f"peak {d['peak'] * 100:+.0f}%  w50 {d['width50'] * 100:+.0f}%  area {d['area'] * 100:+.0f}%")
    print("  feed match error max %.2f%%, other feed error %.0f-%.0f%%" % (100 * max(b for _, b, _ in fd.values()),
          100 * min(c for _, _, c in fd.values()), 100 * max(c for _, _, c in fd.values())))


def main():
    ap = argparse.ArgumentParser(description="论文用的算例: 规划并把结果存到 paper/data/")
    ap.add_argument("names", nargs="*", help="只跑这几个算例; 不给 = 全部")
    ap.add_argument("--list", action="store_true", help="列出算例")
    ap.add_argument("--model", action="store_true", help="只算沉积模型核对数据")
    ap.add_argument("--repeat", type=int, default=1, help="每个算例跑几次(第 2 次起存成 <名字>_r2 ...)")
    ap.add_argument("--backend", choices=("auto", "numpy", "torch"), default="auto")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if args.list:
        for n, (demo, kw) in CASES.items():
            print(f"{n:<26} {demo:<18} {kw}")
        return
    _os.makedirs(DATA, exist_ok=True)
    if args.model or not args.names:
        model_data()
    if args.model:
        return
    for n in args.names:
        if n not in CASES:
            raise SystemExit(f"未知算例 {n}; 可选: {', '.join(CASES)}")
    for n in args.names or list(CASES):
        for i in range(args.repeat):
            run_case(n, args.backend, args.batch, "" if i == 0 else f"_r{i + 1}")


if __name__ == "__main__":
    main()

"""
工艺参数和实验数据的统一入口。规划器里用到的物理量都从这里读, 不在各个脚本里手写。

每个量的来源:
  二维模型参数   Parameter.ini, 再用最新一次全 AP 辨识结果覆盖 k_2 / a / critical_time /
                 multi_before_critical_time (parameter_identification_All_AP/parameter_2026-06-0x_*_ag_0_all_APs.npy);
                 phi_m = pi/2 是辨识脚本里固定的写法。
  三维模型参数   Parameter_3d.ini (项目里没有单独的三维辨识结果)。
  工艺窗口       实验记录: 走速、喷距、轨道步距来自 diagnostics_peak_all_APs/peak_metrics_cu_fe_all_APs.csv,
                 送粉率来自 ap2_ap3_smoothed_15mean_profiles/ap2_ap3_smoothed_15mean_profile_index.csv。
  时间换算       STEP_TIME_S: 一个仿真步 = 1 ms。这个数不在任何参数文件里, 是核对出来的:
                 辨识时单道算例的步数 = int(喷嘴宽度 / 走速 / 1 ms), 即喷嘴扫过一个点所停留的毫秒数。
                 verify_step_time() 会用未改动的主仿真把 AP1 的 30 个算例重跑一遍并和记录的仿真峰高对比。
  入射角         angle_efficiency(): 斜着喷时沉积量相对垂直喷的比例。来自参数辨识里每个喷射角(0/15/30/45°)单独
                 拟合的参数(同一批 2026-04 的辨识, 每个角度 9 组 AP1 单道实验): 二维模型里沉积量 ∝ a * sqrt(pi / k_2),
                 所以比例 = (a_角度 / a_0) * sqrt(k2_0 / k2_角度)。45° 以上没有实验, 按 30°->45° 的斜率线性外推到 0。
                 三维用 Parameter_3d.ini 里 [Particle] 的粉末材料(powder_material_3d)。
  机械臂加速度   ROBOT_ACCEL_MAX_M_S2: 喷嘴沿轨道的加速度上限。项目的参数文件和实验记录里都没有这个量,
                 数值是使用者 2026-11-16 给定的 2 m/s2。
  机械臂走速     ROBOT_SPEED_MAX_MM_S: 喷头(喷嘴端点)和喷涂点的速度上限, 没有下限。使用者 2026-12-11 定的
                 "喷头的速度先限制 500 以内"(暂定; 之前 2026-11-17 给的是 1500 mm/s)。
                 实验只做过 250-500 mm/s, 沉积模型只在这个范围里核对过。
  三维轨道间距   TRACK_STEP_MM: 三维连续路径默认的轨道间距。使用者 2026-11-17 定的 2 mm(间距大, 掉头少);
                 实验只做过 0.5-1.5 mm。二维规划器和三维的 passes / gated 走法仍用实验步距的中位数。

运行本文件可以打印读到的全部数值并执行上述核对:  python shape_control/cs_process.py
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import ROOT

import csv

import numpy as np

import read_parameters

STEP_TIME_S = 1e-3
ROBOT_ACCEL_MAX_M_S2 = 2.0
ROBOT_SPEED_MAX_MM_S = 500.0
TRACK_STEP_MM = 2.0

IDENT_DIR = _os.path.join(_os.path.dirname(ROOT), "parameter_identification_All_AP")
IDENT_FILE = {"cu": "parameter_2026-06-05_cu_ag_0_all_APs.npy", "fe": "parameter_2026-06-06_fe_ag_0_all_APs.npy"}
ANGLE_FILES = {                                                       # 同一批(2026-04)按喷射角分别辨识的参数 [k_2, a, ...]
    "cu": {0: "parameter_2026-04-10_cu_ag_0.npy", 15: "parameter_2026-04-10_cu_ag_15.npy",
           30: "parameter_2026-04-10_cu_ag_30.npy", 45: "parameter_2026-04-10_cu_ag_45.npy"},
    "fe": {0: "parameter_2026-04-10_fe_ag_0.npy", 15: "parameter_2026-04-11_fe_ag_15.npy",
           30: "parameter_2026-04-11_fe_ag_30.npy", 45: "parameter_2026-04-11_fe_ag_45.npy"},
}
PEAK_CSV = _os.path.join(IDENT_DIR, "diagnostics_peak_all_APs", "peak_metrics_cu_fe_all_APs.csv")
CASE_CSV = _os.path.join(IDENT_DIR, "ap2_ap3_smoothed_15mean_profiles", "ap2_ap3_smoothed_15mean_profile_index.csv")


def _rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _values(rows, column):
    out = []
    for r in rows:
        text = (r.get(column) or "").strip().replace(",", ".")
        if text:
            out.append(float(text))
    return out


def experiments():
    """实验做过的工艺条件。返回各量出现过的取值(升序)以及最常用的喷距。"""
    peak, case = _rows(PEAK_CSV), _rows(CASE_CSV)
    standoffs = _values(peak, "nozzle_distance")
    return dict(
        speeds=sorted(set(_values(peak, "velocity"))),              # mm/s
        standoffs=sorted(set(standoffs)),                           # mm
        standoff_most_used=max(set(standoffs), key=standoffs.count),
        track_steps=sorted(set(_values(peak, "step"))),             # mm
        tracks=sorted(set(_values(peak, "tracks"))),
        layers=sorted(set(_values(case, "Anzahl der Schichten"))),
        feeds=sorted(set(_values(case, "Pulverfoerderrate"))),      # 1/min
        n_cases=len(peak),
    )


def angle_efficiency(material):
    """
    入射角 -> 沉积量相对垂直喷的比例。返回 (角度 deg, 比例), 中间线性插值。
    比例 = (a_角度 / a_0) * sqrt(k2_0 / k2_角度): 二维质量分布 exp(-k_2 (r/R)^2) 的积分正比于 sqrt(pi / k_2)。
    45° 以上没有实验, 按 30°->45° 的斜率线性外推到 0(这一段是假设)。
    """
    files = ANGLE_FILES[material]
    k20, a0 = np.load(_os.path.join(IDENT_DIR, files[0]))[:2]
    ang = sorted(files)
    val = []
    for g in ang:
        k2, a = np.load(_os.path.join(IDENT_DIR, files[g]))[:2]
        val.append(float(a / a0 * np.sqrt(k20 / k2)))
    slope = (val[-1] - val[-2]) / (ang[-1] - ang[-2])
    zero = ang[-1] - val[-1] / slope if slope < 0 else 90.0
    return np.array(ang + [min(zero, 90.0)], dtype=float), np.array(val + [0.0])


def powder_material_3d():
    """Parameter_3d.ini 里 [Particle] 的粉末材料, 换成辨识结果用的名字(cu / fe)。read_parameters 只读了基板的 material。"""
    import configparser
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";", "#"))
    cfg.read(_os.path.join(ROOT, "Parameter_3d.ini"), encoding="utf-8")
    name = cfg["Particle"]["material"].strip().lower()
    table = {"iron": "fe", "steel": "fe", "316l": "fe", "fe": "fe", "copper": "cu", "cu": "cu"}
    if name not in table:
        raise ValueError(f"Parameter_3d.ini 的粉末材料 {name!r} 没有按角度辨识的参数")
    return table[name]


def params_2d(material="cu", feed_rpm=None):
    """二维模型参数: Parameter.ini + 最新辨识结果。feed_rpm=None 表示用 ini 里的送粉率。"""
    p = read_parameters.parameters("Parameter.ini")
    k2, a, crit, multi = np.load(_os.path.join(IDENT_DIR, IDENT_FILE[material]))
    p.modell_k_2, p.modell_a = float(k2), float(a)
    p.modell_critical_time, p.modell_multi_before_critical_time = float(crit), float(multi)
    p.modell_phi_m = np.pi / 2
    if feed_rpm is not None:
        p.rpm_n = float(feed_rpm) / 60.0
    p.show_plot = False
    return p


def params_3d(feed_rpm=None):
    """三维模型参数: 原样读取 Parameter_3d.ini。"""
    p = read_parameters.parameters("Parameter_3d.ini")
    if feed_rpm is not None:
        p.rpm_n = float(feed_rpm) / 60.0
    p.show_plot = False
    return p


def steps_per_pass(p, speed):
    """二维: 以 speed (mm/s) 走一遍, 相当于在该轨道位置喷多少个仿真步(喷嘴宽度 / 走速 / 1 ms)。"""
    return p.nozzle_r / float(speed) / STEP_TIME_S


def verify_step_time(verbose=False):
    """用未改动的主仿真重跑 AP1 单道算例, 和 CSV 里记录的仿真峰高比。返回最大相对误差。"""
    import creat_geometry, get_nozzle_trajectory, simulationCore_2d
    simulationCore_2d.ic.disable()
    feeds = experiments()["feeds"]
    worst = 0.0
    for r in _rows(PEAK_CSV):
        if r["ap"] != "AP1":
            continue
        v, dist, recorded = float(r["velocity"]), float(r["nozzle_distance"]), float(r["peak_sim"])
        best = None
        for feed in feeds:
            p = params_2d(r["material_fit"], feed)
            p.trajectory_form = "repeat"
            p.repeat_parameter = np.array([int(steps_per_pass(p, v)), 0.0, dist, 0.0])
            p.bound = np.array([-12, 12, 0.05, 0, dist + 15, 0.05, 0, 1, 0.1], dtype=float)
            g = creat_geometry.substrat_geometry(p)
            s = simulationCore_2d.simulation_2d(p, get_nozzle_trajectory.nozzle_trajectory(p, g), g)
            s.simulation_start_simple()
            peak = float(np.max(s.substrat_deko[:, 1] - s.substrat[:, 1]))
            err = abs(peak - recorded) / recorded
            if best is None or err < best[0]:
                best = (err, feed, peak)
        worst = max(worst, best[0])
        if verbose:
            print(f"  {r['material_fit']} {r['case_id']:<10} {v:>4.0f} mm/s {dist:>3.0f} mm | 记录 {recorded:.4f}  "
                  f"重跑 {best[2]:.4f} (送粉 {best[1]:g}/min, {int(steps_per_pass(p, v))} 步)  误差 {best[0] * 100:.2f}%")
    return worst


if __name__ == "__main__":
    e = experiments()
    print(f"实验记录 ({e['n_cases']} 组):")
    print(f"  走速 mm/s      {e['speeds']}")
    print(f"  喷距 mm        {e['standoffs']}  (最常用 {e['standoff_most_used']:g})")
    print(f"  轨道步距 mm    {e['track_steps']}")
    print(f"  道数           {e['tracks']}    层数 {e['layers']}")
    print(f"  送粉率 1/min   {e['feeds']}")
    print("\n规划器用到的模型参数(读自参数文件; 二维的 k_2 / a / critical_time / multi_before_critical_time 来自辨识结果):")
    for name, p in (("二维 cu", params_2d("cu")), ("二维 fe", params_2d("fe")), ("三维", params_3d())):
        print(f"{name}:")
        print(f"  喷斑形状   nozzle_r={p.nozzle_r:g} mm  displacement_angle={p.displacement_angle:g} rad  k_2={p.modell_k_2:.4f}")
        print(f"  沉积量     a={p.modell_a:.6f}  送粉率 rpm={p.rpm_n * 60:g}/min  volumen={p.volumen:g}")
        print(f"  沉积效率   k={p.modell_k:g}  phi_m={p.modell_phi_m:.4f}  (phi_m 接近 90 度, 效率基本恒为 1)")
        if name.startswith("二维"):
            print(f"  起始阶段   critical_time={p.modell_critical_time:.2f}  multi_before_critical_time="
                  f"{p.modell_multi_before_critical_time:.3f}  a_1_rescale={p.modell_a_1_rescale:g}  a_1_mode={p.modell_a_1_mode}")
            print(f"  网格步长   {p.bound[2]:g} mm")
        else:
            print(f"  轨迹/基板  喷距 mastercam_surface_offset_mm={p.mastercam_surface_offset_mm:g} mm  "
                  f"基板 geometry_3d={p.geometry_name}  网格步长={p.bound[2]:g} mm")
        if p.rpm_n * 60 not in e["feeds"]:
            print(f"  注意       ini 里的送粉率 {p.rpm_n * 60:g}/min 不在实验做过的 {e['feeds']} 之内; "
                  f"规划器默认用 ini 的值, 可用 feed_rpm= 指定")
    print("\n规划器从实验记录取的工艺条件:")
    print(f"  走速范围 {min(e['speeds']):g}-{max(e['speeds']):g} mm/s (实验最小/最大)   "
          f"轨道间距 {np.median(e['track_steps']):g} mm (实验步距的中位数)   "
          f"二维喷距 {e['standoff_most_used']:g} mm (实验最常用)")
    v_lo, v_hi, a = min(e["speeds"]), max(e["speeds"]), ROBOT_ACCEL_MAX_M_S2 * 1000.0
    print(f"\n机械臂加速度上限 {ROBOT_ACCEL_MAX_M_S2:g} m/s2 (使用者给定, 不是从项目文件读的; 三维规划器用它):")
    print(f"  从静止加速到 {v_lo:g} / {v_hi:g} mm/s 需要 {v_lo ** 2 / (2 * a):.1f} / {v_hi ** 2 / (2 * a):.1f} mm;  "
          f"从 {v_lo:g} 加速到 {v_hi:g} mm/s 需要 {(v_hi ** 2 - v_lo ** 2) / (2 * a):.1f} mm")
    print(f"机械臂走速上限 {ROBOT_SPEED_MAX_MM_S:g} mm/s, 没有下限 (使用者给定; 实验只做过 {v_lo:g}-{v_hi:g} mm/s):")
    print(f"  按上面的加速度, 从静止加速到 {ROBOT_SPEED_MAX_MM_S:g} mm/s 需要 {ROBOT_SPEED_MAX_MM_S ** 2 / (2 * a):.1f} mm")
    print(f"三维连续路径的轨道间距 {TRACK_STEP_MM:g} mm (使用者定的; 实验做过的步距 {e['track_steps']} mm)")
    print("\n入射角对沉积量的影响(各喷射角单独辨识的参数, 相对垂直喷; 最后一个点是外推到 0):")
    for mat in ("cu", "fe"):
        ang, val = angle_efficiency(mat)
        print(f"  {mat}: " + ", ".join(f"{g:g}° {v:.2f}" for g, v in zip(ang, val)))
    print(f"  三维模型的粉末材料: {powder_material_3d()} (Parameter_3d.ini [Particle])")
    print(f"\n核对 1 步 = {STEP_TIME_S * 1e3:g} ms: 用主仿真重跑 AP1 的单道实验算例, 步数 = int(喷嘴宽度 / 走速 / 1 ms),")
    print(f"和项目里记录的仿真峰高比较。这些算例当时的送粉率是 {e['feeds']} 之一, CSV 里没有逐条记,")
    print("所以每个算例两种都算, 取对得上的那个(和上面规划器用的 ini 送粉率无关):")
    print(f"  最大相对误差 {verify_step_time(verbose=True) * 100:.2f}%")

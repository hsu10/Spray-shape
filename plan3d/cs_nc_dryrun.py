"""
空跑程序(Trockenlauf): 不开枪、不送气、不送粉, 机器人按我们写的 NC 程序在喷涂区上方 HEIGHT mm 走一遍, 回答四个问题:
  A 姿态约定: 只改 A、只改 B、只改 C 各 POSE_DEG 度, 拍照和两种约定的预测对比(从实验室程序反推是 CBA, P-CHAN-00112 = 2);
  B 工具点(TCP)在哪: 倾斜时喷嘴口横移多少(TCP 在喷嘴口: 不动; 在喷嘴口前 L mm: 约 2 L sin(POSE_DEG / 2));
    另外量参考姿态下喷嘴口到板的距离;
  C 控制器是否按程序给的时间走: 沿 X 直线往返, G93 每 DT 一段, 加速度 A_TEST, 速度 V_LAB 和 V_MAX(喷头速度上限);
  D 一条规划好的喷嘴竖直轨迹(--plan)按 G93 走: 不开 #HSC 一遍, 开 #HSC 一遍。
开头结尾、关节位姿、动态参数(G129/G131/...)、#HSC 设置、喷涂姿态、第一层喷涂面和喷涂区都从参考程序(--ref, 实验室的
平板程序)里读。开枪 M100、切压力 M104、送粉 M102/M103、PLC 闭环 M110/M111、扫描触发 M130/M131 一律注释掉
(和实验室的 ohnePulverohneMB 版本一样)。
输出(--out 目录下的子文件夹 <name>_max<最高速度>mm_s, 最高速度 = 程序里所有我们写的动作中最快的, mm/s): Steuerung_lesen_<版本>.NC(只读、不动机器: 把 CNC 版本、运动学、T6/T1 的刀具数据、姿态角模式写进文件),
<name>.NC(带计时: #TIMER 和 #MSG SAVE 写文件), <name>_ohne_Timer.NC(控制器不认计时指令时用),
<name>_Protokoll.md(中文记录单: 流程、预测、要记的数)。
用法(在 cs_simulation/ 下):
  ../../cs/bin/python shape_control/plan3d/cs_nc_dryrun.py --ref <实验室平板程序.NC> --out <目录>
  (--ref 也可以用环境变量 CS_LAB_REF_NC 给; 实验室程序是 0809226_v2_Rechteck_ohnePulverohneMB_v2.NC)
"""
from __future__ import annotations

import argparse
import datetime
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DEFAULT = os.environ.get("CS_LAB_REF_NC")    # 实验室平板程序的路径: --ref 或环境变量(本机路径不写进代码)
PLAN_DEFAULT = os.path.join(HERE, "..", "outputs", "plan3d_tian_40x6x1_vertical_traj.npy")

HEIGHT = 100.0       # 测试动作在第一层喷涂面上方多高 mm(空跑, 留足余量)
POSE_DEG = 15.0      # 姿态测试每次转多少度
L_TCP = 30.0         # 预测用: 若 TCP 在喷嘴口前这么远(= 喷距)
DT = 0.01            # G93 每段的时间 s(和规划器 B 样条控制点间隔一样)
STEP_S = 1e-3        # 规划轨迹文件 1 ms 一个点
A_TEST = 2000.0      # 合成往返的加速度 mm/s2(= 使用者定的喷嘴端点上限 2 m/s2)
V_LAB = 375.0        # 合成往返的第一种速度 mm/s(实验室程序的 F22500)
LINE_L = 200.0       # 合成往返的行程 mm
ROUND_TRIPS = 3      # 每种速度往返几次
A_LEAD = 1500.0      # 规划轨迹前后补的加速/减速直线段的加速度 mm/s2(规划轨迹在基板外带着速度开始和结束)
F_SLOW = 3000.0      # 慢速移动 mm/min(50 mm/s): 下降、到起点、回去
F_HULL = 6000.0      # 走包络 mm/min(100 mm/s)
T_ORI = 3.0          # 只转姿态的段用 G93 给的时间 s(15° 用 3 s)。不用 G94 F: 编程手册 12.20, F 只作用于进给轴组(默认 X/Y/Z),
                     # 其余轴随动; X/Y/Z 不动时手册没规定姿态轴多快, 可能按允许的最高速度转
MIN_BLOCK = 0.5      # G93 段最短时间 = MIN_BLOCK * DT, 更短的余数并到前一段(免得比插补周期还短)
DWELL_PHOTO = 8.0    # 每个姿态停多久 s(拍照)
DWELL_START = 1.0    # 计时段前后停多久 s(从静止开始、到静止结束)
V_LIMIT_TOL = 0.5    # 安全检查: 速度最多比 V_MAX 高这么多 mm/s(舍入)
ACC_LIMIT = 2050.0   # 安全检查: G93 段(按段平均速度差分)的最大加速度 mm/s2
X_MARGIN, Y_MARGIN = 10.0, 30.0   # 安全检查: 测试动作最多超出参考喷涂区这么多 mm
OFF_CODES = ("M100", "M102", "M103", "M104", "M110", "M111", "M130", "M131")   # 空跑里必须注释掉的 M 代码
NUM = r"-?\d+(?:\.\d*)?"




def speed_limit():
    """喷头速度上限 mm/s: cs_process.py 里的 ROBOT_SPEED_MAX_MM_S(使用者给定)。直接读文本, 不 import(那会切换工作目录)。"""
    with open(os.path.join(HERE, "..", "cs_process.py"), encoding="utf-8") as f:
        return float(re.search(r"^ROBOT_SPEED_MAX_MM_S = ([0-9.]+)", f.read(), re.M).group(1))


V_MAX = speed_limit()                 # 使用者 2026-12-11: "喷头的速度先限制 500 以内"
V_LIMIT = V_MAX + V_LIMIT_TOL


# ---------- 读参考程序 ----------
def code_of(line):
    """一行 NC 去掉 ; 后的注释和行首行号。"""
    return re.sub(r"^N\d+\s+", "", line.split(";")[0].strip())


def axis_value(code, k):
    m = re.search(rf"(?<![A-Z0-9=]){k}({NUM})(?![=\d])", code)
    return None if m is None else float(m.group(1))


def parse_reference(path):
    """
    实验室的平板程序 -> 程序头、关节位姿、开头那段(反向间隙动作和机床数据)、T6 的接近点和姿态、第一层喷涂面和喷涂区。
    只认平板(第一层喷涂面法线离竖直 < 2°): 测试高度按"喷涂面上方 HEIGHT"定。
    """
    raw = [l.rstrip("\r\n") for l in open(path, encoding="latin-1")]
    codes = [code_of(l) for l in raw]
    find = lambda pat, lo=0, hi=None: next(i for i in range(lo, len(codes) if hi is None else hi) if re.search(pat, codes[i]))
    i_m6 = find(r"\bM6\b")
    header = [c for c in codes[:i_m6] if c and not c.startswith(("%", "("))]
    mcs = []                                          # (#MCS ON 行, #MCS OFF 行, 第一条 G0)
    i = 0
    while i < len(codes):
        if codes[i].startswith("#MCS ON"):
            j = find(r"^#MCS OFF", i + 1)
            g0 = find(r"^G0\b", i + 1, j)
            mcs.append((i, j, g0))
            i = j
        i += 1
    i_t6 = find(r"\bM6\s+T6\b")
    i_on = find(r"^#HSC ON", i_t6)
    i_off = find(r"^#HSC OFF", i_on)
    first = mcs[0]
    ritual = [l.strip() for l in raw[first[2] + 1:first[1]] if l.strip()]
    approach = codes[find(r"^G0\b", i_t6, i_on)]
    g1 = codes[find(r"^G1\b", i_on, i_off)]
    st = {k: axis_value(approach, k) for k in "XYZABC"}
    pts = []
    for c in codes[i_on:i_off]:
        if re.match(r"G0?1\b", c):
            for k in "XYZ":
                v = axis_value(c, k)
                if v is not None:
                    st[k] = v
            pts.append((st["X"], st["Y"], st["Z"]))
    P = np.array(pts)
    c = P - P.mean(0)
    n = np.linalg.eigh(c.T @ c)[1][:, 0]
    tilt = np.degrees(np.arccos(abs(n[2])))
    assert tilt < 2.0, f"参考程序第一层喷涂面倾斜 {tilt:.1f}°: 这个空跑生成器只认平板程序"
    x2 = re.search(r"X2=(" + NUM + ")", g1)
    assert x2 and abs(float(x2.group(1))) < 1e-6, "参考程序的 X2(外部倾斜轴)不是 0: 这个空跑生成器只认平板程序"
    pose = lambda k: re.sub(r"^G0\s+", "", codes[k])
    return dict(path=path, header=header, ritual=ritual,
                start_pose=pose(first[2]),
                pre_t6=pose([m for m in mcs if m[1] < i_t6][-1][2]),
                post_t6=pose(next(m for m in mcs if m[0] > i_off)[2]),
                end_pose=pose(mcs[-1][2]),
                approach=np.array([axis_value(approach, k) for k in "XYZ"]),
                ori=tuple(axis_value(g1, k) for k in "ABC"),
                layer_z=float(np.median(P[:, 2])),
                area=(P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()),
                layer_tilt=tilt)


# ---------- 两种姿态约定的预测 ----------
def rot(axis, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


# 名字: (A, B, C -> 姿态矩阵, 喷射方向是哪根工具轴)。工具轴是从实验室程序反推的: 平板上垂直于板面、朝向板的那根。
CONVENTIONS = {
    "CBA(P-CHAN-00112 = 2, 推测)": (lambda A, B, C: rot("z", A) @ rot("y", B) @ rot("x", C), np.array([0.0, 0.0, 1.0])),
    "YPR(P-CHAN-00112 = 0, 默认)": (lambda A, B, C: rot("z", C) @ rot("y", -B) @ rot("x", A), np.array([0.0, -1.0, 0.0])),
}


def main_direction(v):
    i = int(np.argmax(np.abs(v[:2])))
    return ("+" if v[i] > 0 else "-") + "XY"[i]


def predict(fn, axis, ref, pose):
    """从参考姿态 ref 转到 pose: 喷射方向怎么变; 若 TCP 在喷嘴口前 L_TCP, 喷嘴口怎么移。"""
    R0, R = fn(*ref), fn(*pose)
    d0, d = R0 @ axis, R @ axis
    ang = np.degrees(np.arccos(np.clip(d @ d0, -1.0, 1.0)))
    if ang < 0.5:
        other = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u0, u = R0 @ other, R @ other
        spin = abs(np.degrees(np.arctan2(np.cross(u0, u) @ d0, u0 @ u)))
        return f"喷射方向不变, 喷嘴绕自己的轴转 {spin:.0f}°; 喷嘴口不动"
    move = -L_TCP * (d - d0)
    return (f"喷射方向歪 {ang:.0f}°, 喷向 {main_direction(d - d0)} 那边; "
            f"喷嘴口: TCP 在喷嘴口则不动, TCP 在喷嘴口前 {L_TCP:.0f} mm 则向 {main_direction(move)} 移约 {np.linalg.norm(move[:2]):.0f} mm")


# ---------- 轨迹 ----------
def stroke(L, v_max, a, dt):
    """从静止到静止走 L(梯形或三角形速度), 每 dt 一段: (各段终点的位移, 各段时间, 总时间, 最高速度)。最后一段是余数。"""
    v = min(v_max, np.sqrt(a * L))
    t_acc = v / a
    s_acc = 0.5 * a * t_acc ** 2
    t_flat = (L - 2.0 * s_acc) / v
    T = 2.0 * t_acc + t_flat

    def s(t):
        if t <= t_acc:
            return 0.5 * a * t * t
        if t <= t_acc + t_flat:
            return s_acc + v * (t - t_acc)
        return L - 0.5 * a * (T - t) ** 2

    ts = list(np.arange(1, int(np.ceil(T / dt - 1e-9))) * dt)
    if ts and T - ts[-1] < MIN_BLOCK * dt:            # 余数太短就并到前一段
        ts.pop()
    ts = np.array(ts + [T])
    return np.array([s(t) for t in ts]), np.diff(np.concatenate(([0.0], ts))), T, v


def round_trips(start, L, v_max, a, dt, n):
    """沿 +X 走 L 再回来, n 次: (段终点 (M,3), 段时间, 总时间, 最高速度)。"""
    s, t, T, v = stroke(L, v_max, a, dt)
    P, times = [], []
    for _ in range(n):
        for sign, base in ((1.0, 0.0), (-1.0, L)):
            x = base + sign * s
            P.append(np.column_stack((start[0] + x, np.full_like(x, start[1]), np.full_like(x, start[2]))))
            times.append(t)
    return np.vstack(P), np.concatenate(times), 2 * n * T, v


def ramp_points(p, v, a, dt, into):
    """
    匀加速直线: into=True 从静止加速到速度 v、正好在 p 到 v(返回 起点, 各段终点, 各段时间);
    into=False 从 p 以速度 v 出发减速到静止(返回 各段终点, 各段时间)。
    """
    speed = float(np.linalg.norm(v))
    d, T = v / speed, speed / a
    ts = list(np.arange(1, int(np.ceil(T / dt - 1e-9))) * dt)
    if ts and T - ts[-1] < MIN_BLOCK * dt:
        ts.pop()
    ts = np.array(ts + [T])
    tau = np.diff(np.concatenate(([0.0], ts)))
    if into:                                          # 位置 = p - d (v T - v t + a t^2 / 2)... 写成离终点的距离
        s_left = speed * (T - ts) - 0.5 * a * (T - ts) ** 2
        start = p - d * (0.5 * a * T * T)
        return start, p - d[None, :] * s_left[:, None], tau
    s = speed * ts - 0.5 * a * ts ** 2
    return p + d[None, :] * s[:, None], tau


def plan_blocks(traj, center, z_base):
    """
    规划轨迹(主仿真格式 6 x N, 1 ms; 喷嘴竖直) -> 程序坐标里每 DT 一段: 前后补从静止加速 / 减速到静止的直线;
    绕竖直轴转 -90°(规划的 y 方向 -> 程序 +X, 让长边顺着喷涂区), 包围盒中心放到 center; z = z_base + 喷嘴抬高量。
    返回 (起点, 段终点, 段时间, 时长分解)。
    """
    assert np.abs(traj[3:]).max() < 1e-9, "这条规划轨迹喷嘴有倾斜: 空跑只用喷嘴竖直的规划(cs_plan3d.py --vertical)"
    step = int(round(DT / STEP_S))
    idx = np.arange(0, traj.shape[1], step)
    if idx[-1] != traj.shape[1] - 1:
        idx = np.append(idx, traj.shape[1] - 1)
    if idx[-1] - idx[-2] < MIN_BLOCK * step:          # 最后一段太短: 并到前一段
        idx = np.delete(idx, -2)
    P = traj[:3, idx].T
    tau = np.diff(idx) * STEP_S
    v_in, v_out = (P[1] - P[0]) / tau[0], (P[-1] - P[-2]) / tau[-1]
    v_in[2] = v_out[2] = 0.0                          # 前后补的段水平走
    start, P_in, t_in = ramp_points(P[0], v_in, A_LEAD, DT, into=True)
    P_out, t_out = ramp_points(P[-1], v_out, A_LEAD, DT, into=False)
    Q = np.vstack((P_in, P[1:], P_out))
    times = np.concatenate((t_in, tau, t_out))
    allp = np.vstack((start, Q))
    c = 0.5 * (allp[:, :2].min(0) + allp[:, :2].max(0))
    z0 = P[0, 2]

    def place(A):
        return np.column_stack((center[0] + (A[:, 1] - c[1]), center[1] - (A[:, 0] - c[0]), z_base + (A[:, 2] - z0)))

    parts = dict(lead_in=float(t_in.sum()), plan=float(tau.sum()), lead_out=float(t_out.sum()))
    return place(start[None, :])[0], place(Q), times, parts


def merge_tiny(start, P, times, eps=1e-4):
    """去掉长度几乎为 0 的段(时间并到下一段), G93 下零长度的段可能报错。"""
    keep_P, keep_t, prev, carry = [], [], np.asarray(start, float), 0.0
    for p, t in zip(P, times):
        if np.linalg.norm(p - prev) < eps:
            carry += t
            continue
        keep_P.append(p)
        keep_t.append(t + carry)
        prev, carry = p, 0.0
    if carry and keep_t:
        keep_t[-1] += carry
    return np.array(keep_P), np.array(keep_t)


def check_section(name, start, P, times, z_min, box):
    """安全检查: 速度、加速度(按段平均速度差分)、最低高度、XY 范围。返回 (最高速度, 最大加速度)。"""
    seg = np.diff(np.vstack((start, P)), axis=0)
    vel = seg / times[:, None]
    speed = np.linalg.norm(vel, axis=1)
    acc = np.linalg.norm(np.diff(vel, axis=0), axis=1) / (0.5 * (times[1:] + times[:-1]))
    assert speed.max() <= V_LIMIT, f"{name}: 最高速度 {speed.max():.0f} mm/s 超过 {V_LIMIT:.0f}"
    assert acc.max() <= ACC_LIMIT, f"{name}: 最大加速度 {acc.max():.0f} mm/s2 超过 {ACC_LIMIT:.0f}"
    assert P[:, 2].min() >= z_min - 1e-6, f"{name}: 最低 Z {P[:, 2].min():.2f} 低于 {z_min:.2f}"
    x0, x1, y0, y1 = box
    assert (P[:, 0].min() >= x0 and P[:, 0].max() <= x1 and P[:, 1].min() >= y0 and P[:, 1].max() <= y1), \
        f"{name}: 超出允许的 XY 范围"
    assert times.min() >= MIN_BLOCK * DT - 1e-9, f"{name}: 有一段时间短于 {MIN_BLOCK * DT * 1000:g} ms"
    return float(speed.max()), float(acc.max())


def check_feeds(text):
    """
    安全检查: G94 下所有 F(mm/min)换成 mm/s 不超过 V_LIMIT, 返回最大的那个。G93 的段在 check_section 里按段查;
    G0 快移照搬实验室程序(G129 的百分比), 速度由控制器的快移参数决定, 不在这里。
    """
    mode, worst = "G94", 0.0
    for line in text.splitlines():
        c = code_of(line)
        if re.search(r"\bG93\b", c):
            mode = "G93"
        if re.search(r"\bG94\b", c):
            mode = "G94"
        m = re.search(rf"\bF({NUM})", c)
        if m and mode == "G94":
            worst = max(worst, float(m.group(1)) / 60.0)
    assert worst <= V_LIMIT, f"G94 的进给 {worst:.0f} mm/s 超过 {V_LIMIT:.0f}"
    return worst


# ---------- 写程序 ----------
class Program:
    """NC 行: (种类, 文本)。种类 'n' 有行号; 'raw' 原样; 'note' 注释; 'timer' 只在带计时的版本里有(另一版变成注释)。"""

    def __init__(self):
        self.items, self.n = [], 0

    def add(self, code, comment=None, kind="n"):
        self.n += 1
        self.items.append((kind, f"N{self.n} {code}" + (f"    ;{comment}" if comment else "")))

    def timer(self, code):
        self.add(code, kind="timer")

    def raw(self, line):
        self.items.append(("raw", line))

    def note(self, text):
        self.items.append(("note", f";{text}"))

    def section(self, title):
        self.items.append(("note", ""))
        self.items.append(("note", f";===== {title} ====="))
        return self.n + 1                             # 这一段第一行的行号

    def render(self, with_timer):
        out = []
        for kind, text in self.items:
            if kind == "timer" and not with_timer:
                out.append(";" + re.sub(r"^N\d+\s+", "", text) + "    ;(ohne Timer)")
            else:
                out.append(text)
        return "\n".join(out) + "\n"


def words(p, ori):
    return f"X{p[0]:.4f} Y{p[1]:.4f} Z{p[2]:.4f} A{ori[0]:.4f} B{ori[1]:.4f} C{ori[2]:.4f} X1=0.0000 X2=0.0000"


def comment_off_codes(line):
    """开枪/送粉/扫描/PLC 的 M 代码: 没注释的注释掉。"""
    c = line.split(";")[0]
    if any(re.search(rf"\b{m}\b", c) for m in OFF_CODES):
        return ";" + line + "    ;Trockenlauf: aus"
    return line


def build(ref, plan_path, name):
    ori = ref["ori"]
    x0, x1, y0, y1 = ref["area"]
    P0 = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), ref["layer_z"] + HEIGHT])
    box = (x0 - X_MARGIN, x1 + X_MARGIN, y0 - Y_MARGIN, y1 + Y_MARGIN)
    a0, b0, c0 = ori
    poses = [("A", (a0 - POSE_DEG, b0, c0)), ("B", (a0, b0 + POSE_DEG, c0)), ("C", (a0, b0, c0 + POSE_DEG))]

    # C: 合成往返; D: 规划轨迹
    c_start = P0 - np.array([0.5 * LINE_L, 0.0, 0.0])
    C1 = round_trips(c_start, LINE_L, V_LAB, A_TEST, DT, ROUND_TRIPS)
    C2 = round_trips(c_start, LINE_L, V_MAX, A_TEST, DT, ROUND_TRIPS)
    traj = np.load(plan_path)
    d_start, dP, dT, d_parts = plan_blocks(traj, P0[:2], P0[2])
    dP, dT = merge_tiny(d_start, dP, dT)
    checks = {}
    for key, (st_, P_, T_) in dict(C1=(c_start, C1[0], C1[1]), C2=(c_start, C2[0], C2[1]), D=(d_start, dP, dT)).items():
        checks[key] = check_section(key, st_, P_, T_, P0[2], box)
    allxy = np.vstack((C1[0], C2[0], dP, d_start[None, :], P0[None, :]))[:, :2]
    hull = (allxy[:, 0].min() - 5.0, allxy[:, 0].max() + 5.0, allxy[:, 1].min() - 5.0, allxy[:, 1].max() + 5.0)
    hull = (max(hull[0], box[0]), min(hull[1], box[1]), max(hull[2], box[2]), min(hull[3], box[3]))

    pr = Program()
    rows = []                                         # 记录单的流程表: (段, 起始行号, 做什么, 看/记什么, 计划时间)
    pr.raw(f"%{name}")
    pr.raw("(TROCKENLAUF - Leerlauf ohne Pistole, ohne Gas, ohne Pulver, ohne Scanner, ohne SPS-Regelung)")
    pr.raw(f"(erzeugt {datetime.date.today().isoformat()} von shape_control/plan3d/cs_nc_dryrun.py)")
    pr.raw(f"(Referenz: {os.path.basename(ref['path'])})")
    for c in ref["header"]:
        pr.add(c)
    pr.add("G94", "Vorschub in mm/min (Grundzustand)")
    pr.timer('#FILE NAME [MSG="trockenlauf_zeiten.txt"]')
    pr.timer(f'#MSG SAVE ["{name} Start"]')

    n = pr.section("Start: wie Laborprogramm, dann Pose vor T6")
    pr.add("M6 T1", "wie Laborprogramm")
    pr.add("#MCS ON")
    pr.add(f"G0 {ref['start_pose']}", "Startpose (Gelenkwinkel)")
    for line in ref["ritual"]:
        pr.raw(comment_off_codes(line))
    pr.add(f"G0 {ref['pre_t6']}", "NEU: Gelenk-Uebergang Startpose -> Pose vor T6")
    pr.add("#MCS OFF")
    pr.add("M6 T6")
    pr.raw(";G04 0.5 M110    ;Trockenlauf: aus")
    pr.add(f"G0 {words(ref['approach'], ori)}", "Anfahrpunkt T6 wie Laborprogramm")
    pr.add(f"G1 {words((P0[0], P0[1], ref['approach'][2]), ori)} F{F_SLOW:.0f}", "NEU: ueber Testpunkt")
    pr.add(f"G1 {words(P0, ori)} F{F_SLOW:.0f}", f"runter auf Testpunkt P0 ({HEIGHT:.0f} mm ueber Lage 1)")
    rows.append(("开头", n, "和实验室程序一样到起始关节位姿; 新: 关节直接走到 T6 前的位姿; 到 T6 接近点, 平移到测试点上方, "
                 f"慢慢降到测试点 P0(第一层喷涂面上方 {HEIGHT:.0f} mm)", "单段慢速看每一步, 尤其两处 NEU", "-"))

    n = pr.section("H: Huelle (Bereich der Testbewegungen), langsam")
    corners = [(hull[0], hull[2]), (hull[1], hull[2]), (hull[1], hull[3]), (hull[0], hull[3]), (hull[0], hull[2])]
    for k, (cx, cy) in enumerate(corners):
        pr.add(f"G1 {words((cx, cy, P0[2]), ori)} F{F_HULL:.0f}", ["Ecke -X -Y", "1. Strecke: nach +X", "2. Strecke: nach +Y",
                                                                    "nach -X", "nach -Y"][k])
    pr.add(f"G1 {words(P0, ori)} F{F_HULL:.0f}", "zurueck zu P0")
    rows.append(("H 包络", n, f"以 100 mm/s 沿所有测试动作的外框走一圈(X {hull[0]:.0f}…{hull[1]:.0f}, Y {hull[2]:.0f}…{hull[3]:.0f})",
                 "看有没有东西挡着; 记下 +X、+Y 是哪个方向(第一段往 +X, 第二段往 +Y), 后面看照片要用", "-"))

    n = pr.section("A/B: Orientierung (nur A, nur B, nur C je 15 Grad), Fotos")
    pr.add(f"G04 {DWELL_PHOTO:g}", "FOTO: Referenzpose, Abstand Duesenmund-Platte messen")
    for label, pose in poses:
        pr.add("G93", "Zeit pro Satz in s (Orientierung ohne Bahnbewegung)")
        pr.add(f"G1 {words(P0, pose)} F{T_ORI:.4f}", f"nur {label} um {POSE_DEG:g} Grad in {T_ORI:g} s")
        pr.add("G94")
        pr.add(f"G04 {DWELL_PHOTO:g}", f"FOTO: Pose {label}")
        pr.add("G93")
        pr.add(f"G1 {words(P0, ori)} F{T_ORI:.4f}", f"zurueck zur Referenzpose in {T_ORI:g} s")
        pr.add("G94")
        pr.add("G04 2")
    rows.append(("A/B 姿态", n, f"在 P0 停住: 参考姿态 → 只改 A → 回 → 只改 B → 回 → 只改 C → 回; "
                 f"每次转姿态固定用 {T_ORI:g} s(G93), 每个姿态停 {DWELL_PHOTO:g} s",
                 "整段录视频或每个姿态拍照(同一个机位, 尺子立在包络外); 参考姿态下读喷嘴口到板面的距离", "约 1 min"))

    def timed(title, label, key, start, P, times, plan_s, hsc=False):
        nn = pr.section(title)
        pr.add(f"G1 {words(start, ori)} F{F_SLOW:.0f}", "zum Start")
        pr.add(f"G04 {DWELL_START:g}")
        if hsc:
            pr.add("#HSC ON", "wie Laborprogramm (BSPLINE PATH_DEV/TRACK_DEV aus dem Kopf)")
        pr.timer(f"#TIMER CLEAR SYN [ID={key}]")
        pr.timer(f"#TIMER START SYN [ID={key}]")
        pr.add("G93", "F = Zeit pro Satz in s")
        for p, t in zip(P, times):
            pr.add(f"G1 {words(p, ori)} F{t:.4f}")
        pr.add("G94", "zurueck auf mm/min")
        pr.timer(f"#TIMER READ SYN [ID={key}]")
        pr.timer(f'#MSG SAVE ["{label}: Plan {plan_s:.3f} s, Ist %d ms", V.G.TIMER[{key}]]')
        pr.timer(f"#TIMER STOP SYN [ID={key}]")
        if hsc:
            pr.add("#HSC OFF")
        pr.add(f"G04 {DWELL_START:g}")
        pr.add(f"G1 {words(P0, ori)} F{F_SLOW:.0f}", "zurueck zu P0")
        return nn

    v2 = C2[3]
    n = timed(f"C1: Gerade hin und her, {V_LAB:.0f} mm/s, a = {A_TEST / 1000:g} m/s2, G93", f"C1 {V_LAB:.0f}mm/s", 11,
              c_start, C1[0], C1[1], C1[2])
    rows.append(("C1 计时", n, f"沿 X 往返 {ROUND_TRIPS} 次, 行程 {LINE_L:.0f} mm, 最高 {V_LAB:.0f} mm/s, 加减速 {A_TEST / 1000:g} m/s²",
                 "秒表(备用); 控制器写文件", f"{C1[2]:.3f} s"))
    n = timed(f"C2: Gerade hin und her, {v2:.0f} mm/s, a = {A_TEST / 1000:g} m/s2, G93", f"C2 {v2:.0f}mm/s", 12,
              c_start, C2[0], C2[1], C2[2])
    rows.append(("C2 计时", n, f"同上, 最高 {v2:.0f} mm/s(喷头速度上限; 先加速、匀速、再减速)", "同上", f"{C2[2]:.3f} s"))
    d_total = float(dT.sum())
    n = timed("D1: geplante Bahn (Duese senkrecht), ohne HSC, G93", "D1 Plan ohne HSC", 13, d_start, dP, dT, d_total)
    rows.append(("D1 规划轨迹", n, f"规划的田字轨迹(喷嘴竖直), 不开 #HSC; 前后各补一段加速/减速直线", "同上", f"{d_total:.3f} s"))
    n = timed("D2: geplante Bahn, mit HSC (wie Laborprogramm), G93", "D2 Plan mit HSC", 14, d_start, dP, dT, d_total, hsc=True)
    rows.append(("D2 规划轨迹 + HSC", n, "同一条轨迹, 开 #HSC(和实验室程序一样的 B 样条平滑); 如果这里报错, 记下报错, 后面不用跑了",
                 "同上; 报错就拍屏幕", f"{d_total:.3f} s"))

    n = pr.section("Ende: hoch, Pose nach T6, Startpose, wie Laborprogramm")
    pr.add(f"G1 {words((P0[0], P0[1], ref['approach'][2]), ori)} F{F_SLOW:.0f}", "hoch")
    pr.add(f"G1 {words(ref['approach'], ori)} F{F_SLOW:.0f}", "zum Anfahrpunkt T6")
    pr.timer(f'#MSG SAVE ["{name} Ende"]')
    pr.add("#MCS ON")
    pr.add(f"G0 {ref['post_t6']}", "Pose nach T6 wie Laborprogramm")
    pr.add(f"G0 {ref['end_pose']}", "NEU: Gelenk-Uebergang -> Endpose (= Startpose)")
    pr.add("#MCS OFF")
    pr.add("M5")
    pr.add("#CS OFF ALL")
    pr.add("M30")
    rows.append(("结尾", n, "升回 T6 接近点, 关节走到 T6 后的位姿, 新: 再直接走到起始位姿, 程序结束", "单段慢速看 NEU 那一步", "-"))

    texts = {True: pr.render(True), False: pr.render(False)}
    for t in texts.values():                         # 最后再查一遍: 不能有没注释的开枪/送粉/扫描/PLC 代码
        for line in t.splitlines():
            c = line.split(";")[0]
            assert not any(re.search(rf"\b{m}\b", c) for m in OFF_CODES), f"没注释的 M 代码: {line}"
    checks["G94"] = (max(check_feeds(t) for t in texts.values()), 0.0)
    info = dict(P0=P0, box=box, hull=hull, poses=poses, checks=checks, C1=C1[2:], C2=C2[2:], D=(d_total, d_parts),
                rows=rows, n_lines=len(texts[True].splitlines()), plan=plan_path)
    return texts, info


READ_FILE = "steuerung_daten.txt"


def read_program(name):
    """
    只读程序(没有任何运动指令): 选上 T6 和 T1(和实验室程序一样用 M6), 把控制器里的数据用 #MSG SAVE 写进 READ_FILE:
    CNC 版本、运动学变换是否打开和运动学编号、两把刀的刀具号/长度/轴偏置/刀具运动学参数(TCP 偏置和工具姿态)/有效总偏置
    (刀具 + 通道参数里的机器人尺寸)。新版内核才有的 KIN_TYPE(V3.1.3080.09)和 ORI_ROTATION_ANGLE(= P-CHAN-00112,
    V3.1.3131.0)放在最后: 老内核在那里报错时, 前面的数据已经写进文件。变量名和版本要求按编程手册 PDF(版本 1.33)核对过。
    """
    rows = [('#FILE NAME [MSG="' + READ_FILE + '"]', "Ausgabedatei"),
            (f'#MSG SAVE ["{name} Start"]', None),
            ('#MSG SAVE ["CNC_RELEASE %d", V.G.CNC_RELEASE]', "alte Syntax"),
            ('#MSG SAVE ["CNC_VERSION %d.%d.%d.%d", V.G.CNC_VERSION.MAJOR, V.G.CNC_VERSION.MINOR, '
             'V.G.CNC_VERSION.BUILD, V.G.CNC_VERSION.PATCH]', "ab V2.11.2800"),
            ('#MSG SAVE ["TRAFO_ACTIVE %d KIN_ID %d", V.G.TRAFO_ACTIVE, V.G.KIN_ID]', "Kinematik aktiv? welche ID?")]
    for tool in (6, 1):
        rows.append((f"M6 T{tool}", "Werkzeug anwaehlen wie im Laborprogramm, keine Bewegung"))
        rows.append((f'#MSG SAVE ["T{tool}: T_AKT %d D_AKT %d WZ_AKT.KIN_ID %d WZ_AKT.L %f", '
                     'V.G.T_AKT, V.G.D_AKT, V.G.WZ_AKT.KIN_ID, V.G.WZ_AKT.L]', None))
        rows.append((f'#MSG SAVE ["T{tool}: WZ_AKT.V[0..5]' + " %f" * 6 + '", '
                     + ", ".join(f"V.G.WZ_AKT.V[{i}]" for i in range(6)) + "]", "Achsversaetze"))
        for var, what in (("WZ_AKT.KIN_PARAM", "Kinematikparameter des Werkzeugs (0.1 um, 1e-4 Grad)"),
                          ("TOTAL_KIN_OFFSET", "Gesamtversatz Werkzeug + Kanalparameter (0.1 um, 1e-4 Grad)")):
            for k0 in range(0, 70, 10):
                rows.append((f'#MSG SAVE ["T{tool}: {var}[{k0}..{k0 + 9}]' + " %f" * 10 + '", '
                             + ", ".join(f"V.G.{var}[{i}]" for i in range(k0, k0 + 10)) + "]", what if k0 == 0 else None))
    rows.append(('#MSG SAVE ["neuere Variablen:"]', "ab hier koennen aeltere CNC-Versionen mit Fehler abbrechen"))
    rows.append(('#MSG SAVE ["KIN_TYPE %d", V.G.KIN_TYPE]', "ab V3.1.3080.09"))
    rows.append(('#MSG SAVE ["ORI_ROTATION_ANGLE %d", V.G.ORI_ROTATION_ANGLE]', "= P-CHAN-00112, ab V3.1.3131.0"))
    rows.append((f'#MSG SAVE ["{name} Ende"]', None))
    rows.append(("M30", None))
    for code, _ in rows:                              # 每条消息: 格式符个数 = 参数个数 <= 10
        if code.startswith("#MSG"):
            n_fmt, n_par = len(re.findall(r"%[dfus]", code)), code.count("V.G.")
            assert n_fmt == n_par <= 10, code
    out = [f"%{name}", "(NUR LESEN - keine Achsbewegung. Schreibt Steuerungsdaten in die Datei " + READ_FILE + ")",
           f"(erzeugt {datetime.date.today().isoformat()} von shape_control/plan3d/cs_nc_dryrun.py)"]
    for n, (code, comment) in enumerate(rows, 1):
        out.append(f"N{n} {code}" + (f"    ;{comment}" if comment else ""))
    text = "\n".join(out) + "\n"
    assert not re.search(r"\bG0?[0-3]\b", "\n".join(c for c, _ in rows)), "读数程序里不能有运动指令"
    return text, len(rows)


def protocol(ref, info, name, read_name):
    P0, ori = info["P0"], ref["ori"]
    L = []
    L.append(f"# 空跑测试 {name} 记录单\n")
    L.append(f"生成: {datetime.date.today().isoformat()}, `shape_control/plan3d/cs_nc_dryrun.py`。"
             f"参考程序: `{os.path.basename(ref['path'])}`(平板, X2 = 0)。\n")
    L.append("## 文件\n")
    L.append(f"- `{read_name}.NC`: **先跑这个**。没有任何运动指令, 只读控制器里的数据, 写进 `{READ_FILE}`(见下一节)。")
    L.append(f"- `{name}.NC`: 空跑, 带计时。每个计时段的实际用时由控制器写进文件 `trockenlauf_zeiten.txt`(用 `#TIMER` 和 `#MSG SAVE`)。")
    L.append(f"- `{name}_ohne_Timer.NC`: 同一个空跑程序, 计时那几行改成了注释, 行号不变。"
             "控制器如果在 `#FILE`、`#TIMER`、`#MSG` 这几行报错, 就换这个跑, 用秒表计时。\n")
    L.append("## 第 0 步: 读控制器数据(机器人不动)\n")
    L.append(f"`{read_name}.NC` 只选刀具(`M6 T6`、`M6 T1`, 和实验室程序一样), 然后把下面这些写进 `{READ_FILE}`。"
             "有了它们, 大部分问题不用拷参数文件也能回答:\n")
    L.append("| 读什么 | 回答什么 |")
    L.append("|---|---|")
    L.append("| CNC 版本号 | 后面哪些变量可用 |")
    L.append("| 运动学变换是否打开、运动学编号 | 是不是 6 轴机器人运动学(编号 45 = KIN_TYP_45) |")
    L.append("| T6、T1 的刀具号、长度、轴偏置、刀具运动学参数 | T6 的工具点(TCP)在法兰坐标系里的位置和工具姿态 |")
    L.append("| 有效总偏置(刀具 + 通道参数, 0…69 号) | 机器人各段尺寸, 以后能离线算关节角、查奇异点和关节限位 |")
    L.append("| 姿态角模式 `ORI_ROTATION_ANGLE` | A/B/C 的约定, 等于 P-CHAN-00112(2 = CBA) |\n")
    L.append("- 最后两个变量(`KIN_TYPE`、`ORI_ROTATION_ANGLE`)是新版内核才有的(V3.1.3080.09 和 V3.1.3131.0 起)。"
             "如果程序在这两行报错停下, 没关系: 前面的数据已经写进文件。记下报错的行号就行; 这时 A/B/C 的约定靠空跑的姿态测试来定。")
    L.append(f"- 在控制器电脑上搜 `{READ_FILE}`, 拷回来。")
    L.append("- 程序里只读不写: 没有给任何变量赋值, 也不改参数。\n")
    L.append("## 安全\n")
    L.append("- 开枪 M100、切压力 M104、送粉 M102/M103、PLC 闭环 M110/M111、扫描触发 M130/M131 都注释掉了, 和实验室的 `ohnePulverohneMB` 版本一样。"
             "空跑时气和粉都关着。")
    hull, area = info["hull"], ref["area"]
    L.append(f"- 所有测试动作都在第一层喷涂面上方 {HEIGHT:.0f} mm(Z = {P0[2]:.2f}), XY 在实验室平板程序的喷涂区附近。"
             f"喷涂区是 X {area[0]:.0f}…{area[1]:.0f}, Y {area[2]:.0f}…{area[3]:.0f}; 测试动作的外框(H 包络)是 "
             f"X {hull[0]:.0f}…{hull[1]:.0f}, Y {hull[2]:.0f}…{hull[3]:.0f}, 在 Y 方向比喷涂区宽出约 "
             f"{max(area[2] - hull[2], hull[3] - area[3]):.0f} mm, X 方向在喷涂区以内。")
    L.append("- 有两处关节过渡是实验室程序里没有的, 程序里标了 `NEU`: 开头从起始位姿直接走到 T6 前的位姿, 结尾从 T6 后的位姿直接走到起始位姿。")
    L.append(f"- 喷头速度上限 {V_MAX:.0f} mm/s(使用者定的)。我们写的动作都在这以内: G93 的计时段按每段算, 普通移动看 F。"
             "例外是 G0 快移(起始位姿、T6 接近点、T6 后的位姿, 和上面两处 NEU 关节过渡): 照搬实验室程序的做法, 按程序头里 "
             "`G129` 设的快移百分比走, 喷头多快由控制器的快移参数决定, 我们算不出来。实验室程序每次也是这样走的; 第一遍低倍率时注意看。")
    L.append("- **第一遍**: 单段运行、倍率调低(比如 10–20%), 看完整个流程, 尤其是 H 包络和两处 NEU。")
    L.append("- **第二遍**: 倍率 100%。计时只有在 100% 下才算数, 倍率低于 100% 时控制器会按比例放慢。")
    L.append("- 人待在喷涂房外面, 有人守着急停。量距离、拍照都从外面做。")
    L.append(f"- 板和夹具按 `{os.path.basename(ref['path'])}` 那次的方式装: 外部倾斜轴 X2 = 0(平放), 坐标系 `#CS DEF[1][]`。"
             "最近的实验室程序用的是 X2 = 30(斜放); 本程序会把 X2 转回 0。夹具如果换过位置, 先不要跑。\n")
    L.append("## 准备\n")
    L.append(f"- **尺子**: 竖着立在板上, 放在 H 包络外面(离包络边至少 30 mm), 在相机里和喷嘴口同框。"
             f"**不要放在测试动作下面**: 喷嘴口最低大约在板上方 {HEIGHT:.0f}–{HEIGHT + L_TCP:.0f} mm, 比一把立着的尺子的顶端还低。")
    L.append("- **相机**: 运行前固定好(三脚架或夹子), 放在机器人够不着的地方。A/B 那一段整段录视频, 比按时拍照省事。"
             "最好两个机位: 一个顺着 X 方向看(看得出往 ±Y 歪), 一个顺着 Y 方向看(看得出往 ±X 歪); 只有一个就斜 45° 放。")
    L.append("- **秒表**: 备用。控制器不认计时指令、换 `_ohne_Timer` 版本时用。")
    L.append("- **方向**: H 包络第一段往 +X, 第二段往 +Y。先在喷涂房里认好这两个方向(比如 +X 朝门), 后面对照片要用。\n")
    L.append("## 测试点和姿态\n")
    L.append(f"- 测试点 P0 = X {P0[0]:.2f}, Y {P0[1]:.2f}, Z {P0[2]:.2f}: 喷涂区中心, 第一层喷涂面(Z {ref['layer_z']:.2f})上方 {HEIGHT:.0f} mm。")
    L.append(f"- 参考姿态 A {ori[0]:g} B {ori[1]:g} C {ori[2]:g}(实验室程序喷平板时的姿态, 喷嘴竖直朝下)。\n")
    L.append("## 流程\n")
    L.append("| 段 | 从第几行开始 | 机器人做什么 | 看什么 / 记什么 | 计划时间 |")
    L.append("|---|---|---|---|---|")
    for sec, n, what, obs, t in info["rows"]:
        L.append(f"| {sec} | N{n} | {what} | {obs} | {t} |")
    L.append("")
    L.append("## 姿态测试的预测\n")
    L.append(f"每个姿态只改一个角, 改 {POSE_DEG:g}°。方向用程序坐标(+X、+Y 在 H 包络里看出来)。照片对上哪一列, 就是哪种约定。\n")
    names = list(CONVENTIONS)
    L.append("| 姿态 | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for label, pose in info["poses"]:
        cells = [predict(fn, ax, ori, pose) for fn, ax in CONVENTIONS.values()]
        L.append(f"| 只改 {label}: A {pose[0]:g} B {pose[1]:g} C {pose[2]:g} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("两种以外的结果(比如歪的方向都不对)也照实记下来, 那说明约定不是这两种。\n")
    L.append("## 要记的数\n")
    L.append("| 项目 | 记录 |")
    L.append("|---|---|")
    for item in ["H 包络: +X 方向(例如 朝门 / 朝窗)", "H 包络: +Y 方向", "参考姿态: 喷嘴口到板面的竖直距离 mm",
                 "只改 A: 喷射方向怎么变 / 喷嘴口移了多少 mm、往哪边", "只改 B: 同上", "只改 C: 同上",
                 f"C1 秒表 s(计划 {info['C1'][0]:.3f})", f"C2 秒表 s(计划 {info['C2'][0]:.3f})",
                 f"D1 秒表 s(计划 {info['D'][0]:.3f})", f"D2 秒表 s(计划 {info['D'][0]:.3f})",
                 "报错(行号、屏幕上的文字, 拍照)", "第二遍是否 100% 倍率"]:
        L.append(f"| {item} | |")
    L.append("")
    L.append(f"参考姿态下的距离: 如果实验室程序喷涂时喷嘴口离板 s mm, 这里应读到约 {HEIGHT:.0f} + s mm。"
             "它告诉我们实验室程序实际用的喷距, 但分不出 TCP 在哪(那个平面本身就是按同一个 TCP 定的)。TCP 在哪要看倾斜时喷嘴口动没动。\n")
    L.append("## 带回来\n")
    L.append(f"1. 控制器电脑上的 `{READ_FILE}`(第 0 步写的)和 `trockenlauf_zeiten.txt`(空跑写的): 在控制器电脑上搜这两个文件名。"
             "`trockenlauf_zeiten.txt` 每行是一个计时段: 计划多少秒, 实际多少 ms。实际比计划长, 说明控制器在限速。")
    L.append("2. 照片 / 视频: 每个姿态各一张(同一个机位), 有报错就拍屏幕。")
    L.append("3. 参数文件(拿得到更好, 拿不到也行): 找到 `hochlauf.lis`(启动列表), 把它所在的整个文件夹拷走。"
             "轴的加速度上限只在这里面, 程序读不出来(`#MACHINE DATA` 只能写, 不能读); 拿不到的话, 就看空跑计时有没有被放慢。\n")
    ck = info["checks"]
    L.append("## 生成时做过的检查\n")
    L.append(f"- 计时段的最高速度 / 最大加速度: C1 {ck['C1'][0]:.0f} mm/s / {ck['C1'][1] / 1000:.2f} m/s², "
             f"C2 {ck['C2'][0]:.0f} mm/s / {ck['C2'][1] / 1000:.2f} m/s², D {ck['D'][0]:.0f} mm/s / {ck['D'][1] / 1000:.2f} m/s²; "
             f"普通移动(G94)最快 {ck['G94'][0]:.0f} mm/s。都不超过喷头速度上限 {V_MAX:.0f} mm/s(G0 快移除外, 见上)。")
    d_total, parts = info["D"]
    L.append(f"- D 的时间: 前面加速 {parts['lead_in']:.3f} s + 规划轨迹 {parts['plan']:.3f} s + 后面减速 {parts['lead_out']:.3f} s = {d_total:.3f} s。"
             f"规划文件: `{os.path.basename(info['plan'])}`。")
    L.append(f"- 所有测试动作 Z ≥ {P0[2]:.2f}; XY 在 X {info['box'][0]:.0f}…{info['box'][1]:.0f}, Y {info['box'][2]:.0f}…{info['box'][3]:.0f} 以内;"
             "输出里没有没注释的 M100/M102/M103/M104/M110/M111/M130/M131。")
    L.append(f"- 程序共 {info['n_lines']} 行。")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="生成空跑程序(Trockenlauf): 姿态约定、TCP、控制器计时、规划轨迹")
    ap.add_argument("--ref", default=REF_DEFAULT, required=REF_DEFAULT is None,
                    help="实验室的平板程序(读开头结尾、姿态、喷涂区); 不给就用环境变量 CS_LAB_REF_NC")
    ap.add_argument("--plan", default=PLAN_DEFAULT, help="喷嘴竖直的规划轨迹 *_traj.npy(cs_plan3d.py --vertical 的输出)")
    ap.add_argument("--out", required=True, help="输出目录; 程序放进它下面的子文件夹 <name>_max<最高速度>mm_s")
    ap.add_argument("--name", default="Trockenlauf_v1", help="程序名 / 文件名")
    args = ap.parse_args()
    ref = parse_reference(args.ref)
    texts, info = build(ref, os.path.abspath(args.plan), args.name)
    read_name = args.name.replace("Trockenlauf", "Steuerung_lesen")
    read_text, n_read = read_program(read_name)
    v_prog = max(info["C1"][1], info["C2"][1], *(v for v, _ in info["checks"].values()))   # 和记录单里写的一致
    out = os.path.join(args.out, f"{args.name}_max{v_prog:.0f}mm_s")
    os.makedirs(out, exist_ok=True)
    files = {f"{read_name}.NC": read_text, f"{args.name}.NC": texts[True], f"{args.name}_ohne_Timer.NC": texts[False],
             f"{args.name}_Protokoll.md": protocol(ref, info, args.name, read_name)}
    for fn, t in files.items():
        with open(os.path.join(out, fn), "w", encoding="ascii" if fn.endswith(".NC") else "utf-8", newline="\r\n") as f:
            f.write(t)
        print("->", os.path.join(out, fn))
    print(f"参考程序: 第一层喷涂面 Z {ref['layer_z']:.3f}(倾斜 {ref['layer_tilt']:.2f}°), 喷涂区 X {ref['area'][0]:.1f}…{ref['area'][1]:.1f}, "
          f"Y {ref['area'][2]:.1f}…{ref['area'][3]:.1f}, 姿态 A {ref['ori'][0]:g} B {ref['ori'][1]:g} C {ref['ori'][2]:g}")
    print(f"测试点 P0 = {np.round(info['P0'], 2)}; 计划时间 C1 {info['C1'][0]:.3f} s, C2 {info['C2'][0]:.3f} s "
          f"(最高 {info['C2'][1]:.0f} mm/s), D {info['D'][0]:.3f} s; 程序 {info['n_lines']} 行")
    for k, (v, a) in info["checks"].items():
        print(f"  {k}: 最高 {v:.0f} mm/s" + (f", 最大加速度 {a / 1000:.2f} m/s2" if a else ""))


if __name__ == "__main__":
    main()

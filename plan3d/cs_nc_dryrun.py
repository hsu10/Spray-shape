"""
冷喷涂空跑，离线生成两组互不调用的 NC、刀具表快照和记录单。
T1 包含包络、姿态、C0 和 D0。C1_D2 单独比较两档往返和原速田字（有/无 HSC）。
只取实验室平板参考的指定几何与白名单程序头，不执行参考中的机床数据写入。
输出的几何和离散差分检查不能代替现场的 KRL、工具、工装和整机轨迹验证。

在 cs_simulation 下:
  ../../cs/bin/python shape_control/plan3d/cs_nc_dryrun.py --ref <平板.NC> --archive <控制柜备份> --out <新目录>
也可使用 CS_LAB_REF_NC 和 CS_CELL_ARCHIVE。定时版用 #TIMER、#MSG SAVE。
"""
from __future__ import annotations

import argparse
import ast
import datetime
import math
import os
import re
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DEFAULT = os.environ.get("CS_LAB_REF_NC")    # 实验室平板程序的路径: --ref 或环境变量(本机路径不写进代码)
ARCHIVE_DEFAULT = os.environ.get("CS_CELL_ARCHIVE")   # 控制柜备份(KUKA "Archive all" 解压后的文件夹), 可选
PLAN_DEFAULT = os.path.join(HERE, "..", "outputs", "plan3d_tian_40x6x1_vertical_traj.npy")

HEIGHT = 100.0       # 相对参考首层拟合面的名义 Z 增量，不代表实体净空
POSE_DEG = 15.0      # 姿态测试每次转多少度
L_TCP = 30.0         # 预测用: 若 TCP 在喷嘴口前这么远(= 喷距)
DT = 0.01            # G93 每段的时间 s(和规划器 B 样条控制点间隔一样)
V_T1_TEST = 200.0    # 低速文件中 C0、D0 的段速上限 mm/s
LINE_L = 200.0       # 合成往返的行程 mm
ROUND_TRIPS = 3      # 每种速度往返几次
A_LEAD = 1500.0      # 规划轨迹前后补的加速/减速直线段的加速度 mm/s2(规划轨迹在基板外带着速度开始和结束)
F_SLOW = 3000.0      # 慢速移动 mm/min(50 mm/s): 下降、到起点、回去
F_HULL = 6000.0      # 走包络 mm/min(100 mm/s)
T_ORI = 3.0          # 只转姿态的段用 G93 给的时间 s(15° 用 3 s)。不用 G94 F: 这台机器的默认进给轴组是 X、Y、Z、A、B、C
                     # (P-CHAN-00011, P-CHAN-00096 = 0; 编程手册 12.20), G94 的 F 是这六个轴合成的"速度"(mm 和度混算);
                     # G93 直接给时间, 不受这个影响
MIN_BLOCK = 0.5      # G93 段最短时间 = MIN_BLOCK * DT, 更短的余数并到前一段(免得比插补周期还短)
DWELL_PHOTO = 8.0    # 每个姿态停多久 s(拍照)
DWELL_START = 1.0    # 计时段前后停多久 s(从静止开始、到静止结束)
X_MARGIN, Y_MARGIN = 10.0, 30.0   # 安全检查: 测试动作最多超出参考喷涂区这么多 mm
NUM = r"-?\d+(?:\.\d*)?"
SCALE = 10000        # NC 坐标与 G93 时长各四位小数
TIMER_IDS = {"C0": 10, "D0": 15, "C1": 11, "C2": 12, "D1": 13, "D2": 14}
GROUPS = {"T1": ("C0", "D0"), "C1_D2": ("C1", "C2", "D1", "D2")}
GUARD = "$IF V.E.REDUCED_SPEED_ACTIVE==FALSE"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def process_limits():
    """读取项目的数值常量，不导入会改变当前工作目录的仿真代码。"""
    keys = ("STEP_TIME_S", "ROBOT_SPEED_MAX_MM_S", "ROBOT_ACCEL_MAX_M_S2")
    tree = ast.parse((Path(HERE).parent / "cs_process.py").read_text(encoding="utf-8"))
    values = {n.targets[0].id: float(ast.literal_eval(n.value)) for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in keys}
    require(all(math.isfinite(values[k]) and values[k] > 0 for k in keys), "无效的项目限值")
    return values[keys[0]], values[keys[1]], 1000 * values[keys[2]]


STEP_S, V_MAX, ACC_LIMIT = process_limits()


# ---------- 读参考程序 ----------
def code_of(line):
    """一行 NC 去掉 ; 后的注释和行首行号。"""
    return re.sub(r"^N\d+\s+", "", line.split(";")[0].strip())


def axis_value(code, k):
    m = re.search(rf"(?<![A-Z0-9=]){k}({NUM})(?![=\d])", code)
    return None if m is None else float(m.group(1))


def first_layer(points):
    """平板参考沿 X 蛇形平扫。按长直道的 Y 回绕分层，只以第一组长道端点拟合。"""
    idx = np.flatnonzero(abs(np.diff(points[:, 0])) > np.ptp(points[:, 0]) / 2)
    require(len(idx) >= 2, "不能从参考程序辨识沿 X 的往返平扫")
    y = (points[idx, 1] + points[idx + 1, 1]) / 2
    dy = np.diff(y)
    require(dy[0] != 0, "无法确定首层的步进方向")
    resets = np.flatnonzero(dy * dy[0] <= 0)
    first = idx[:resets[0] + 1] if len(resets) else idx
    require(len(first) >= 2, "首层不足两条长道")
    ends = np.stack((points[first], points[first + 1]))
    dx = ends[1, :, 0] - ends[0, :, 0]
    require(np.all(dx[1:] * dx[:-1] < 0), "首层不是往返平扫")
    rows = ends.reshape(-1, 3)
    plane, _, rank, _ = np.linalg.lstsq(np.c_[rows[:, :2], np.ones(len(rows))], rows[:, 2], rcond=None)
    tilt = np.degrees(np.arctan(np.linalg.norm(plane[:2])))
    require(rank == 3 and tilt < 2, f"首层拟合异常，倾角 {tilt:.3f}°")
    layer = points[:first[-1] + 2]  # 末道后不再加入换层、抬升等动作
    residual = abs(layer[:, 2] - layer[:, :2] @ plane[:2] - plane[2]).max()
    require(residual <= 2 / SCALE, f"首层不能由一个平面解释，最大残差 {residual:.5f} mm")
    lo, hi = layer[:, :2].min(0), layer[:, :2].max(0)
    center = (lo + hi) / 2
    return dict(area=(lo[0], hi[0], lo[1], hi[1]), layer_tilt=tilt, plane=plane,
                layer_z=float(center @ plane[:2] + plane[2]), layer_max=layer[:, 2].max(),
                passes=len(first), residual=residual)


def parse_reference(path):
    """只支持实验室平板格式。拒绝不认识的头部或位姿，不拼接参考程序的初始化段。"""
    raw = Path(path).read_text(encoding="latin-1").splitlines()
    codes = [code_of(s) for s in raw]
    def find(pattern, start=0, stop=None):
        for i in range(start, len(codes) if stop is None else stop):
            if re.match(pattern, codes[i]):
                return i
        raise ValueError(f"平板参考缺少 {pattern}，起始行 {start+1}")

    # 不允许带入额外的工艺、参数写入或跨程序调用。
    header = [c for c in codes[:find(r"M6\b")] if c and not c.startswith(("%", "("))]
    expected = [r"G90", *(rf"G{g}\s*=\s*\d+(?:\.\d+)?" for g in (129, 233, 131, 133, 134)),
                r"#HSC\s+\[BSPLINE\s+PATH_DEV\s+\d+(?:\.\d+)?\s+TRACK_DEV\s+\d+(?:\.\d+)?\]",
                r"#CS OFF ALL", r"#CS DEF\[1\]\[\]", r"#CS ON\[1\]"]
    require(len(header) == len(expected) and all(re.fullmatch(p, s) for p, s in zip(expected, header)),
            "参考头部不符合已核对的平板模板")
    mcs = []
    for i, line in enumerate(codes):
        if line == "#MCS ON":
            end = find(r"#MCS OFF$", i+1)
            mcs.append(find(r"G0\s", i+1, end))

    def pose(i):
        match = re.fullmatch(r"G0\s+" + r"\s+".join(k+"("+NUM+")" for k in (*"XYZABC", "X1=", "X2=")), codes[i])
        require(match, f"参考第 {i+1} 行 G0 格式异常")
        q = tuple(map(float, match.groups()))
        require(all(map(math.isfinite, q)) and q[-2:] == (0., 0.), "只支持 X1=X2=0 的平板")
        return q

    def joint(i):
        pose(i)
        return codes[i].split(maxsplit=1)[1]

    t6 = find(r"M6\s+T6\b")
    on = find(r"#HSC ON$", t6)
    off = find(r"#HSC OFF$", on + 1)
    require(sum(i < t6 for i in mcs) >= 2 and sum(i > off for i in mcs) >= 2,
            "无法辨识独立的起始、T6 前后及终点关节位姿")
    pre, post = max(i for i in mcs if i < t6), min(i for i in mcs if i > off)
    approach = pose(find(r"G0\s", t6, on))
    retreat = pose(find(r"G0\s", off, post))
    require(approach[3:] == retreat[3:], "进场与离场姿态不一致")
    pts = []
    feed = None
    for line in codes[on+1:off]:
        if not line or line.startswith("("):
            continue
        require(re.match(r"G0?1\s", line), f"参考平扫中存在未识别指令 {line}")
        q = [axis_value(line, k) for k in "XYZABC"]
        require(None not in q and tuple(q[3:]) == approach[3:6] and
                all(re.search(rf"\b{k}=0(?:\.0+)?(?:\s|$)", line) for k in ("X1", "X2")),
                "平扫的坐标、姿态或外部轴不符合参考")
        if not pts:
            feed = axis_value(line, "F")
        pts.append(q[:3])
    require(feed and 0 < feed/60 <= V_MAX, "参考首道进给不在项目上限内")
    return dict(path=path, header=header, start_pose=joint(mcs[0]), pre_t6=joint(pre),
                post_t6=joint(post), end_pose=joint(mcs[-1]), approach=approach[:3], retreat=retreat[:3],
                ori=approach[3:6], v_lab=feed/60, **first_layer(np.array(pts)))



# ---------- 控制柜备份(可选) ----------
def read_archive(path):
    """
    控制柜备份(KUKA "Archive all" 解压后的文件夹), 只读: ISG 的轴参数和通道参数(XML), KUKA 机器数据里的 T1 路径限速。
    单位(ISG 轴参数手册): 软限位 P-AXIS-00177/00178 0.0001°, 速度 P-AXIS-00209/00212 0.001°/s, 加速度 P-AXIS-00001 °/s²,
    斜坡时间 P-AXIS-00195 µs。没给路径就返回 None。
    """
    if not path:
        return None
    isg = os.path.join(path, "C", "KRC", "Roboter", "Config", "User", "Common", "ISGNC")

    def params(fn, prefix):
        with open(os.path.join(isg, fn), encoding="utf-8", errors="replace") as f:
            return dict(re.findall(rf'({prefix}-\d+(?:\.\d+)*) Value="([^"]*)"', f.read()))

    ch, dch = params("sda_mds_1.xml", "P-CHAN"), params("default_sda_mds.xml", "P-CHAN")
    get = lambda k, default=None: ch.get(k, dch.get(k, default))
    names = [get(f"P-CHAN-00006.0.{k}") for k in range(8)]
    axes = {}
    for k, nm in enumerate(names):
        nr = int(get(f"P-CHAN-00035.0.{k}"))
        p = params(f"ax_mds_{nr}.xml", "P-AXIS")
        g = lambda key: p.get(key + ".0", p.get(key))
        require(g("P-AXIS-00018") == "2", f"ax_mds_{nr}: 非转动轴")
        axes[nm] = dict(nr=nr, name=p.get("P-AXIS-00297", f"ax{nr}"), lo=float(g("P-AXIS-00177")) / 1e4,
                        hi=float(g("P-AXIS-00178")) / 1e4, rapid=float(g("P-AXIS-00209")) / 1e3,
                        vmax=float(g("P-AXIS-00212")) / 1e3, acc=float(g("P-AXIS-00001")), ramp=float(g("P-AXIS-00195")) / 1e6,
                        feed=get(f"P-CHAN-00011.0.{k}", "0") == "1")
    with open(os.path.join(path, "KRC", "R1", "Mada", "$machine.dat"), encoding="latin-1") as f:
        md = f.read()
    require(names == [*"XYZABC", "X1", "X2"], "控制柜轴顺序不符")
    internal = Path(path) / "KRC/R1/TP/CNC/Internal"
    require(get("P-CHAN-00119"), "缺少 CNC 启动文件名")
    init = (internal / Path(get("P-CHAN-00119")).name).read_text(encoding="latin-1")
    init = "\n".join(code_of(s) for s in init.splitlines())
    reduced = re.search(r"^\$IF\s+V\.E\.REDUCED_SPEED_ACTIVE\s*==\s*TRUE\s+"
                        r"#VECTOR LIMIT ON\s+\[VEL=(\d+(?:\.\d+)?)\]", init, re.M)
    require(reduced, "不能核对启动程序中的减速条件和 VEL")
    return dict(path=path, reduced=float(reduced[1])/60, axes=axes, names=names, ori_mode=int(get("P-CHAN-00112", "0")),
                kin_type=get("P-CHAN-00032"), kin_id=get("P-CHAN-00262.0"), feed_weakest=get("P-CHAN-00096", "0"),
                v_t1=1000.0 * float(re.search(r"\$VEL_CP_T1=(" + NUM + ")", md).group(1)))


def mcs_values(pose_words):
    """'X-60 Y-116 ... X1=0 X2=0'(#MCS 下的 G0, 关节角) -> {轴名: 度}。"""
    out = {k: axis_value(pose_words, k) for k in "XYZABC"}
    for k in ("X1", "X2"):
        m = re.search(rf"\b{k}=({NUM})", pose_words)
        out[k] = float(m.group(1)) if m else None
    return out


def g0_joint_moves(ref, arc):
    """
    #MCS 下的 G0 关节位姿: 查软限位(留 1°), 算两处新的关节过渡要多久(按程序头 G129 的快移百分比, 不算加减速)。
    没有控制柜数据就返回 None。
    """
    if arc is None:
        return None
    g129 = next(float(m.group(1)) for c in ref["header"] for m in [re.search(r"G129\s*=\s*(" + NUM + ")", c)] if m)
    require(0 < g129 <= 100, "快移速度百分比异常")
    poses = {k: mcs_values(ref[k]) for k in ("start_pose", "pre_t6", "post_t6", "end_pose")}
    for k, q in poses.items():
        for nm, v in q.items():
            a, margin = arc["axes"][nm], (1.0 if nm in tuple("XYZABC") else 0.0)   # 变位机 X1 = 0 是常用位置, 只离下限 0.5°
            require(v is not None and a["lo"] + margin <= v <= a["hi"] - margin,
                    f"{k}: {a['name']} = {v} 不满足软限位和余量要求")
    speed = {nm: a["rapid"] * g129 / 100.0 for nm, a in arc["axes"].items()}

    def duration(p, q):
        return max(abs(q[nm] - p[nm]) / speed[nm] for nm in speed)

    return dict(g129=g129, speed=speed, t_in=duration(poses["start_pose"], poses["pre_t6"]),
                t_out=duration(poses["post_t6"], poses["end_pose"]))


# ---------- 姿态: A/B/C 按 CBA ----------
def rot(axis, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


ORI = lambda A, B, C: rot("z", A) @ rot("y", B) @ rot("x", C)   # CBA = P-CHAN-00112 = 2(A 绕 Z, B 绕 Y', C 绕 X'')
TOOL_AXIS = np.array([0.0, 0.0, 1.0])   # 喷射方向 = 工具 +z(从实验室程序反推: 平板上垂直于板面、朝向板)


def main_direction(v):
    i = int(np.argmax(np.abs(v[:2])))
    return ("+" if v[i] > 0 else "-") + "XY"[i]


def predict(ref, pose):
    """从参考姿态 ref 转到 pose: (喷射方向怎么变, 若 TCP 在喷嘴口前 L_TCP 喷嘴口怎么移, 喷射方向向量)。"""
    R0, R = ORI(*ref), ORI(*pose)
    d0, d = R0 @ TOOL_AXIS, R @ TOOL_AXIS
    ang = np.degrees(np.arccos(np.clip(d @ d0, -1.0, 1.0)))
    if ang < 0.5:
        u0, u = R0 @ np.array([1.0, 0.0, 0.0]), R @ np.array([1.0, 0.0, 0.0])
        spin = abs(np.degrees(np.arctan2(np.cross(u0, u) @ d0, u0 @ u)))
        return f"方向不变, 喷嘴绕竖直的自身轴线转 {spin:.0f}°", "不动(TCP 在喷嘴轴线上时)", d
    move = -L_TCP * (d - d0)
    return (f"歪 {ang:.0f}°, 喷向 {main_direction(d - d0)} 那边",
            f"向 {main_direction(move)} 移约 {np.linalg.norm(move[:2]):.1f} mm", d)


# ---------- 轨迹 ----------
def stroke(L, v_max, a, dt):
    """从静止到静止走 L(梯形或三角形速度), 每 dt 一段: (各段终点的位移, 各段时间, 总时间, 最高速度)。最后一段是余数。"""
    v = min(v_max, np.sqrt(a * L))
    # 先让单程时间向上对齐规划采样周期，再反算对称加速段。
    # 保持 L 和峰值，避免独立舍入末段 F 让换向时的差分加速度超限。
    T = math.ceil((L/v + v/a) / STEP_S - 1e-9) * STEP_S
    if T > 2 * L/v:
        v = 2 * L/T
    t_acc = T - L/v
    a = v/t_acc
    s_acc = 0.5 * v * t_acc
    t_flat = max(0., T - 2*t_acc)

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
    require(speed > 0, "当前加减速过渡需要非零的水平端点速度")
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
    require(traj.ndim == 2 and traj.shape[0] == 6 and traj.shape[1] >= 3 and np.isfinite(traj).all(),
            "需要有限的 6 × N 轨迹")
    require(np.abs(traj[3:]).max() < 1e-9, "空跑只用喷嘴竖直的规划轨迹")
    vel = np.diff(traj[:3], axis=1) / STEP_S
    require(np.linalg.norm(vel, axis=0).max() <= V_MAX + 1e-8, "原始采样轨迹速度超限")
    require(np.linalg.norm(np.diff(vel, axis=1), axis=0).max() / STEP_S <= ACC_LIMIT + 1e-6,
            "原始采样轨迹加速度超限")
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


def jerk_stats(start, P, times):
    """喷头(笛卡尔)的加加速度 m/s³, 按段平均速度两次差分: (p90, p99, 最大)。只是报告, 关节的加加速度要逆运动学才算得出。"""
    vel = np.diff(np.vstack((start, P)), axis=0) / times[:, None]
    tm = 0.5 * (times[1:] + times[:-1])
    acc = np.diff(vel, axis=0) / tm[:, None]
    jerk = np.linalg.norm(np.diff(acc, axis=0), axis=1) / (0.5 * (tm[1:] + tm[:-1])) / 1000.0
    return tuple(float(x) for x in (np.percentile(jerk, 90), np.percentile(jerk, 99), jerk.max()))


def check_section(name, start, P, times, z_min, box, v_limit):
    """核对 NC 小数精度下的段均速度及差分，首尾也按静止边界检查。"""
    xyz = np.vstack((start, P))
    require(len(times) >= 3 and np.isfinite(xyz).all() and np.isfinite(times).all(), f"{name}: 轨迹无效")
    require(times.min() >= MIN_BLOCK * DT, f"{name}: G93 段过短")
    vel = np.diff(xyz, axis=0) / times[:, None]
    speed = np.linalg.norm(vel, axis=1)
    require(speed.min() > 0, f"{name}: 零长度段")
    dv = np.diff(np.vstack((np.zeros(3), vel, np.zeros(3))), axis=0)
    acc = np.linalg.norm(dv, axis=1) * 2 / (np.r_[0, times] + np.r_[times, 0])
    # 仅消除二进制浮点差，远小于一个坐标末位 / 段时长。
    require(speed.max() <= v_limit + 1e-8, f"{name}: 段速 {speed.max():.8f} 超过 {v_limit}")
    require(acc.max() <= ACC_LIMIT + 1e-6, f"{name}: 加速度 {acc.max():.7f} 超过 {ACC_LIMIT} mm/s²")
    x0, x1, y0, y1 = box
    require(xyz[:, 2].min() >= z_min and xyz[:, 0].min() >= x0 and xyz[:, 0].max() <= x1 and
            xyz[:, 1].min() >= y0 and xyz[:, 1].max() <= y1, f"{name}: 超出测试范围")
    return float(speed.max()), float(acc.max())


def export_grid(start, points, times):
    """先对齐实际写出的坐标和段时长，所有计划值都基于这些量。"""
    xyz = np.rint(np.vstack((start, points)) * SCALE) / SCALE
    ticks = np.ceil(times * SCALE - 1e-8)
    return xyz[0], xyz[1:], ticks / SCALE


def check_rendered(text, group, info, ori, timer):
    """回读两种文件，检查每个 G93 块、进给模式、控制指令、分组和计时基准。"""
    sections, p0 = info["sections"], info["P0"]
    lines = [s for s in text.splitlines()[1:] if code_of(s)]
    require(all(re.match(r"^N\d+\s", s) for s in lines), "出现未编号的活动指令")
    codes = [code_of(s) for s in lines]
    require(codes[-1] == "M30" and codes.count("M30") == 1, "程序结尾异常")
    require([c for c in codes if re.search(r"\bM\d+", c, re.I)] == ["M6 T1", "M6 T6", "M5", "M30"],
            "存在未授权的 M 指令或工具选择顺序发生改变")
    require(not any(re.search(r"#MACHINE|\bG91\b|\bV\.[\w.\[\]]+\s*=(?!=)", c, re.I) for c in codes),
            "空跑程序不能写参数或包含增量动作")
    if timer:
        expected = [f"#TIMER {action} SYN [ID={TIMER_IDS[key]}]" for key in GROUPS[group]
                    for action in ("CLEAR", "START", "READ", "STOP")]
        require([c for c in codes if c.startswith("#TIMER")] == expected, "计时器顺序异常")
        for key in GROUPS[group]:
            label = f'{key} Plan {info["plan_t"][key]:.4f} s, Ist %d ms'
            require(f'#MSG SAVE ["{label}", V.G.TIMER[{TIMER_IDS[key]}]]' in codes, "计时标签不符")
    else:
        require(not any(c.startswith(("#FILE", "#MSG", "#TIMER")) for c in codes), "无计时版中存在日志指令")
    conditional = [c for c in codes if c.startswith("$")]
    if group == "C1_D2":
        require(conditional == [GUARD, "$ENDIF"] and codes[0] == GUARD and codes[-2] == "$ENDIF",
                "对比组减速条件缺失")
    else:
        require(not conditional, "低速组不应包含条件跳转")
    xyz = abc = None
    hsc = mcs = timed = False
    found = []
    pose_moves = []
    for c in codes:
        if c in ("#MCS ON", "#MCS OFF"):
            mcs = c.endswith(" ON")
            xyz = abc = None
        elif c in ("#HSC ON", "#HSC OFF"):
            hsc = c.endswith(" ON")
        elif c == "G93":
            require(not timed and xyz is not None, "缺少 G93 前置点")
            timed = True
            pts, times = [xyz], []
        elif c == "G94" and timed:
            timed = False
            if len(times) == 1:
                require(group == "T1" and times == [T_ORI] and pts[0] == pts[1], "姿态测试异常")
                pose_moves.append(abc)
                continue
            require(len(found) < len(GROUPS[group]), "多余的计时段")
            key = GROUPS[group][len(found)]
            found.append(key)
            start, P, F = sections[key]
            require(hsc == (key == "D2") and pts[0] == tuple(start) and
                    np.array_equal(pts[1:], P) and np.array_equal(times, F), f"{key}: 导出内容不符")
            check_section(key, pts[0], np.array(pts[1:]), np.array(times), p0[2], info["box"], info["limits"][key])
        elif c.startswith(("G1 ", "G0 ")):
            require(all(re.search(rf"\b{k}=0(?:\.0+)?(?:\s|$)", c) for k in ("X1", "X2")),
                    f"外部轴目标异常 {c}")
            if mcs:
                require(c.startswith("G0 ") and not timed, "机床坐标系中出现额外动作")
                continue
            xyz = tuple(axis_value(c, k) for k in "XYZ")
            new = tuple(axis_value(c, k) for k in "ABC")
            require(None not in xyz+new and xyz[2] >= p0[2], "笛卡尔位置异常")
            if c.startswith("G1 "):
                f = axis_value(c, "F")
                require(f and f > 0, "F 无效")
                if timed:
                    require(new == ori or xyz == pts[0] == tuple(p0), "平移时意外改变姿态")
                    pts.append(xyz)
                    times.append(f)
                else:
                    require(abc == new and f/60 <= min(V_T1_TEST, V_MAX), "G94 姿态或速度异常")
            abc = new
    require(tuple(found) == GROUPS[group] and not (mcs or timed or hsc), "计时组或结束模式异常")
    expected = [q for *_, pose in info["poses"] for q in (pose, ori)] if group == "T1" else []
    require(pose_moves == expected, "姿态测试顺序异常")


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


def build(ref, plan_path, name, arc=None):
    ori = ref["ori"]
    x0, x1, y0, y1 = ref["area"]
    box = (x0 - X_MARGIN, x1 + X_MARGIN, y0 - Y_MARGIN, y1 + Y_MARGIN)
    # 用拟合面在整个许可矩形上的上界，不把中心高度当作全区最高点。
    x, y, z = ref["plane"]
    top = max(x*u + y*v + z for u in box[:2] for v in box[2:]) + ref["residual"]
    level = math.ceil(max(ref["layer_max"], top) + HEIGHT)
    P0 = np.round([0.5 * (x0 + x1), 0.5 * (y0 + y1), level], 4)
    require(min(ref["approach"][2], ref["retreat"][2]) > level, "进退场点须高于测试面")
    a0, b0, c0 = ori
    # 姿态测试: A 一边(绕竖直轴, 看 TCP 是否在喷嘴轴线上), B 两边(喷嘴口横移量 -> TCP 离喷嘴口多远), C 一边。
    # C 只往 + 转: 参考 C = -179.87, 往 - 转会越过 ±180°, 控制器可能绕远路转 345°。
    poses = [("A", "A", -POSE_DEG, (a0 - POSE_DEG, b0, c0)), ("B+", "B", POSE_DEG, (a0, b0 + POSE_DEG, c0)),
             ("B-", "B", -POSE_DEG, (a0, b0 - POSE_DEG, c0)), ("C", "C", POSE_DEG, (a0, b0, c0 + POSE_DEG))]
    for label, _, _, pose in poses:
        require(all(-180.0 < v <= 180.0 for v in pose), f"{label} 姿态角超出范围")
    if arc is not None:
        require(arc["ori_mode"] == 2, "控制柜姿态约定与 CBA 不符")
        require(V_T1_TEST < min(arc["v_t1"], arc["reduced"]), "低速测试目标不低于备份的减速限值")
    g0 = g0_joint_moves(ref, arc)

    limits = dict(C0=min(V_T1_TEST, V_MAX), C1=ref["v_lab"], C2=V_MAX,
                  D0=min(V_T1_TEST, V_MAX), D1=V_MAX, D2=V_MAX)
    sections = {}
    c_start = P0 - [0.5 * LINE_L, 0., 0.]
    for key in ("C0", "C1", "C2"):
        P, times, _, _ = round_trips(c_start, LINE_L, limits[key], ACC_LIMIT, DT, ROUND_TRIPS)
        sections[key] = export_grid(c_start, P, times)

    traj = np.load(plan_path, allow_pickle=False)
    d_start, dP, dT, _ = plan_blocks(traj, P0[:2], P0[2])
    dP, dT = merge_tiny(d_start, dP, dT)
    d_start, dP, dT = export_grid(d_start, dP, dT)
    sections["D1"] = sections["D2"] = (d_start, dP, dT)
    v_d = np.max(np.linalg.norm(np.diff(np.vstack((d_start, dP)), axis=0), axis=1) / dT)
    # 以最终 D1 的坐标计算统一慢放系数，短尾段同样向上量化，不缩短时间。
    scale = max(1., v_d / limits["D0"])
    sections["D0"] = export_grid(d_start, dP, dT * scale)
    checks = {k: check_section(k, *v, P0[2], box, limits[k]) for k, v in sections.items()}
    plan_t = {k: math.fsum(v[2]) for k, v in sections.items()}
    allxy = np.vstack([v[1] for v in sections.values()] + [c_start, d_start, P0])[:, :2]
    hull = (allxy[:, 0].min() - 5.0, allxy[:, 0].max() + 5.0, allxy[:, 1].min() - 5.0, allxy[:, 1].max() + 5.0)
    hull = (max(hull[0], box[0]), min(hull[1], box[1]), max(hull[2], box[2]), min(hull[3], box[3]))

    info = dict(P0=P0, box=box, hull=hull, poses=poses, checks=checks, plan_t=plan_t, g0=g0,
                arc=arc, plan=plan_path, rows=[], sections=sections, limits=limits)
    texts = {}
    for group in GROUPS:
        variants = motion_files(ref, info, name, group)
        for timer, text in variants.items():
            check_rendered(text, group, info, ori, timer)
            texts[program_name(name, group, timer) + ".NC"] = text
    return texts, info


def program_name(name, group, timer):
    return f"{name}_{group}" + ("" if timer else "_ohne_Timer")


def motion_files(ref, info, name, group):
    P0, ori = info["P0"], ref["ori"]
    pr = Program()
    # 标题和文件名区分计时和无计时，避免控制器日志混淆。
    pr.raw(f"%{program_name(name, group, True)}")
    pr.note("OFFLINE-ENTWURF. BASE, TCP, M6/M07, Vorrichtung und komplette Bahn vor Ort pruefen.")
    pr.note(f"{group}: " + ", ".join(GROUPS[group]) + ". Keine Freigabe fuer den Betrieb.")
    if group == "C1_D2":
        pr.add(GUARD, "Keine Vergleichsfahrt bei aktivem Reduziersignal")
    for c in ref["header"]:
        pr.add(c)
    pr.add("G94")
    pr.timer(f'#FILE NAME [MSG="{MSG_DIR}{TIME_FILE}"]')
    pr.timer(f'#MSG SAVE ["{name}_{group} Start"]')

    start = pr.section("Start: Gelenk-Uebergaenge und Werkzeugwechsel pruefen")
    pr.add("M6 T1", "Werkzeugaufruf inkl. M07 laut Archiv")
    pr.add("#MCS ON")
    pr.add(f"G0 {ref['start_pose']}", "Startpose")
    pr.add(f"G0 {ref['pre_t6']}", "Direkter Uebergang vor T6, offline pruefen")
    pr.add("#MCS OFF")
    pr.add("M6 T6", "Werkzeugaufruf inkl. M07 laut Archiv")
    pr.add(f"G0 {words(ref['approach'], ori)}", "Anfahrpunkt T6")
    pr.add(f"G1 {words((*P0[:2], ref['approach'][2]), ori)} F{F_SLOW:.0f}")
    pr.add(f"G1 {words(P0, ori)} F{F_SLOW:.0f}", "P0")
    info["rows"].append((group, "进场与工具调用", start, pr.n))

    if group == "T1":
        pose_test(pr, info, ori)
    for key in GROUPS[group]:
        block_start = pr.section(f"{key}: G93, " + ("mit HSC" if key == "D2" else "ohne HSC"))
        start, P, times = info["sections"][key]
        pr.add(f"G1 {words(start, ori)} F{F_SLOW:.0f}", "zum Start")
        pr.add(f"G04 {DWELL_START:g}")
        if key == "D2":
            pr.add("#HSC ON")
        ident = TIMER_IDS[key]
        pr.timer(f"#TIMER CLEAR SYN [ID={ident}]")
        pr.timer(f"#TIMER START SYN [ID={ident}]")
        pr.add("G93", "F = Satzzeit in s")
        for p, duration in zip(P, times):
            pr.add(f"G1 {words(p, ori)} F{duration:.4f}")
        pr.add("G94")
        pr.timer(f"#TIMER READ SYN [ID={ident}]")
        pr.timer(f'#MSG SAVE ["{key} Plan {info["plan_t"][key]:.4f} s, Ist %d ms", V.G.TIMER[{ident}]]')
        pr.timer(f"#TIMER STOP SYN [ID={ident}]")
        if key == "D2":
            pr.add("#HSC OFF")
        pr.add(f"G04 {DWELL_START:g}")
        pr.add(f"G1 {words(P0, ori)} F{F_SLOW:.0f}", "zurueck zu P0")
        info["rows"].append((group, key, block_start, pr.n))

    end = pr.section("Rueckzug zum T6-Abfahrpunkt, dann Gelenkbewegungen")
    pr.add(f"G1 {words((*P0[:2], ref['retreat'][2]), ori)} F{F_SLOW:.0f}", "hoch")
    pr.add(f"G1 {words(ref['retreat'], ori)} F{F_SLOW:.0f}", "Abfahrpunkt T6 wie Referenz")
    pr.add("#MCS ON")
    pr.add(f"G0 {ref['post_t6']}", "Gelenkpose nach T6")
    pr.add(f"G0 {ref['end_pose']}", "Direkter Uebergang zur Endpose, offline pruefen")
    pr.add("#MCS OFF")
    pr.add("M5")
    pr.add("#CS OFF ALL")
    pr.timer(f'#MSG SAVE ["{name}_{group} Ende"]')
    if group == "C1_D2":
        pr.add("$ENDIF")
    pr.add("M30")
    info["rows"].append((group, "退场及结束", end, pr.n))
    return {True: pr.render(True),
            False: pr.render(False).replace("%"+program_name(name, group, True)+"\n",
                                            "%"+program_name(name, group, False)+"\n", 1)}


def pose_test(pr, info, ori):
    hull, P0, poses = info["hull"], info["P0"], info["poses"]
    n = pr.section("H: Huelle (Bereich der Testbewegungen), langsam")
    corners = [(hull[0], hull[2]), (hull[1], hull[2]), (hull[1], hull[3]), (hull[0], hull[3]), (hull[0], hull[2])]
    for k, (cx, cy) in enumerate(corners):
        pr.add(f"G1 {words((cx, cy, P0[2]), ori)} F{F_HULL:.0f}", ["Ecke -X -Y", "1. Strecke: nach +X", "2. Strecke: nach +Y",
                                                                    "nach -X", "nach -Y"][k])
    pr.add(f"G1 {words(P0, ori)} F{F_HULL:.0f}", "zurueck zu P0")
    info["rows"].append(("T1", "H 包络", n, pr.n))
    n = pr.section(f"A/B: Orientierung (A, B+, B-, C je {POSE_DEG:g} Grad), Fotos")
    pr.add(f"G04 {DWELL_PHOTO:g}", "FOTO: Referenzpose, Abstand Duesenmund-Platte messen")
    for label, axis, delta, pose in poses:
        pr.add("G93", "Zeit pro Satz in s (Orientierung ohne Bahnbewegung)")
        pr.add(f"G1 {words(P0, pose)} F{T_ORI:.4f}", f"Pose {label}: nur {axis} um {delta:+g} Grad in {T_ORI:g} s")
        pr.add("G94")
        pr.add(f"G04 {DWELL_PHOTO:g}", f"FOTO: Pose {label}")
        pr.add("G93")
        pr.add(f"G1 {words(P0, ori)} F{T_ORI:.4f}", f"zurueck zur Referenzpose in {T_ORI:g} s")
        pr.add("G94")
        pr.add("G04 2")
    info["rows"].append(("T1", "姿态测试", n, pr.n))


# 结果文件写绝对路径，和内核自己的报错日志放在同一目录：
# P-STUP-00170 = /CIFSDev/ROBOTER/Isgnc/diagnose/cnc_err.txt，
# 对应 Windows 的 C:\KRC\Roboter\Isgnc\diagnose\，该目录在"全部归档"的备份里。
MSG_DIR = "/CIFSDev/ROBOTER/Isgnc/diagnose/"
MSG_DIR_WIN = r"C:\KRC\Roboter\Isgnc\diagnose" + "\\"
TIME_FILE = "trockenlauf_zeiten.txt"
READ_FILE = "steuerung_daten.txt"


def read_program(name):
    """不选刀。读取表项 T6、T1，并单独标明当前有效的总偏置。"""
    rows = [('#FILE NAME [MSG="' + MSG_DIR + READ_FILE + '"]', "Ausgabedatei"),
            (f'#MSG SAVE ["{name} Start"]', None),
            ('#MSG SAVE ["CNC_RELEASE %d", V.G.CNC_RELEASE]', "alte Syntax"),
            ('#MSG SAVE ["CNC_VERSION %d.%d.%d.%d", V.G.CNC_VERSION.MAJOR, V.G.CNC_VERSION.MINOR, '
             'V.G.CNC_VERSION.BUILD, V.G.CNC_VERSION.PATCH]', "ab V2.11.2800"),
            ('#MSG SAVE ["TRAFO_ACTIVE %d KIN_ID %d", V.G.TRAFO_ACTIVE, V.G.KIN_ID]', "Kinematik aktiv? welche ID?")]
    rows.append(('#MSG SAVE ["ACTIVE T_AKT %d D_AKT %d", V.G.T_AKT, V.G.D_AKT]', None))

    def array_rows(label, field, size):
        for first in range(0, size, 10):
            end = min(first + 10, size)
            formats = " %f" * (end - first)
            params = ", ".join(f"V.G.{field}[{i}]" for i in range(first, end))
            rows.append((f'#MSG SAVE ["{label} {first}..{end-1}{formats}", {params}]', None))

    for tool in (6, 1):
        field = f"WZ[{tool}]"
        rows.append((f'#MSG SAVE ["TABLE T{tool} OK %d KIN_ID %d L %f", '
                     f'V.G.{field}.OK, V.G.{field}.KIN_ID, V.G.{field}.L]', None))
        array_rows(f"TABLE T{tool} V", field + ".V", 6)
        array_rows(f"TABLE T{tool} KIN_PARAM", field + ".KIN_PARAM", 70)
    array_rows("ACTIVE TOTAL_KIN_OFFSET", "TOTAL_KIN_OFFSET", 70)
    rows.append((f'#MSG SAVE ["{name} Ende"]', None))
    rows.append(("M30", None))
    for code, _ in rows:
        require(code.startswith(("#FILE NAME ", "#MSG SAVE ")) or code == "M30", code)
        if code.startswith("#MSG"):
            require(len(re.findall(r"%[dfus]", code)) == code.count("V.G.") <= 10, code)
    out = [f"%{name}", ";OFFLINE-ENTWURF. Werkzeugtabelle und aktive Versatzdaten, kein Werkzeugaufruf.",
           ";KRL-Vorpositionierung und Start-/Endprogramme vor Ort pruefen."]
    for n, (code, comment) in enumerate(rows, 1):
        out.append(f"N{n} {code}" + (f"    ;{comment}" if comment else ""))
    text = "\n".join(out) + "\n"
    return text, len(rows)


def protocol(ref, info, name, read_name):
    """记录单与 NC 共享段号、输出精度和计划时间。"""
    p0, ori, arc = info["P0"], ref["ori"], info["arc"]
    hull, area = info["hull"], ref["area"]
    L = [f"# {name} 空跑复核记录", "",
         f"{datetime.date.today().isoformat()} · 参考 `{Path(ref['path']).name}` · 轨迹 `{Path(info['plan']).name}`", "",
         "**仅供离线审核，尚未验证实机。** 不要按旧 v4 记录单操作。现场负责人确认以下项目之前，不要上机。", "",
         "- [ ] 参考件实际使用的 KRL 启动文件 ______，BASE 编号及标定 ______，工装版本 ______。",
         "- [ ] 核对 KRL 预定位、CNC 入口的有效 BASE、T6 的实际 TCP、负载、外部轴初始状态和夹具净空。"
         "备份中 cnc_flaeche 使用 BASE 4，cnc_dkp_futter 使用 BASE 6。工具号与 `#CS DEF[1][]` 都不能确定 BASE。",
         "- [ ] 核对现场轴 1 的反向间隙补偿状态。新版不再写机床参数，也省去了相关增量动作，不能撤销旧程序之前做过的更改。",
         "- [ ] 按现场流程确认气、粉、喷枪、扫描和 PLC 的实际状态。主程序仍有 `M6 T1`、`M6 T6`（这里的 T1 是刀具号）。"
         "按备份，换刀子程序会写外部工具变量并发出 M07。确认其作用和程序启动、结束子程序。",
         "- [ ] 复核完整的进退场、H 包络、转姿态、关节直连和外部轴。X1、X2 目标为零，初值非零时会运动。"
         "G0、KRL、工具实体扫过范围、奇异点、碰撞和 HSC 插补均不在下表的验证范围内。",
         "- [ ] 核实控制器的 G93 秒制、计时功能、减速信号、坐标系和现场测试方案。", "",
         "## 程序边界", "",
         f"- `{name}_T1.NC` 仅含包络、姿态、C0 和 D0 测试。D0 返回 P0 后仍有退场动作，最后 M30 结束。文件中没有 C1、C2、D1、D2。",
         f"- `{name}_C1_D2.NC` 是独立的对比程序，包含自己的进退场。入口条件为 `{GUARD}`。"
         "减速信号为真时跳过程序主体。此条件只在入口判断一次，不能替代安全功能或现场许可。",
         "- 同名 `_ohne_Timer.NC` 去掉计时与日志指令，运动行号与对应的计时版一致。"
         "计时版用全局计时器 10–15；备份中只有 KUKA 内部的 start_timer.nc、stop_timer.nc 用计时器 ID 1。"
         f"结果写入控制器 `{MSG_DIR_WIN}{TIME_FILE}`（NC 内写作 `{MSG_DIR}`，与内核报错日志 cnc_err.txt 同目录）。"
         "`#MSG SAVE` 在已有文件末尾追加并带时间戳，两组程序写同一个文件。",
         f"- `{read_name}.NC` 不发运动或换刀指令，通过 V.G.WZ[6] 和 V.G.WZ[1] 读表并写入 `{MSG_DIR_WIN}{READ_FILE}`。"
         "TABLE 是刀具表，ACTIVE 仅对应当时的 T_AKT、D_AKT 和当前变换。不能把一组总偏置归给两把工具。"
         "选用 KRL 启动程序仍可能先移动机器人。"]
    if arc:
        L.append(f"- 备份记录 $VEL_CP_T1 为 {arc['v_t1']:g} mm/s。CNC 启动程序在 REDUCED_SPEED_ACTIVE 为真时"
                 f"另设 {arc['reduced']*60:.0f} mm/min（{arc['reduced']:.3f} mm/s）路径限值。"
                 "不能由 NC 文件名推断实际模式或速度。")
    else:
        L.append("- 本次未指定控制柜备份，所有关于备份的说明均为项目历史记录，未随本次生成核对。")

    L += ["", "## 几何基准", "",
          f"取首组沿 X 往返的 {ref['passes']} 道长直段端点拟合首层平面，排除换层和抬升。"
          f"倾角 {ref['layer_tilt']:.4f}°，中心 Z {ref['layer_z']:.4f} mm，首层最大拟合残差 {ref['residual']:.5f} mm。"
          f"测试面按整个检查矩形内拟合高度上界计入残差，加 {HEIGHT:g} mm 后向上取整，保留水平测试轨迹。"
          "该增量是 NC 坐标偏移，不能当作实测安全间距。", "",
          f"- P0 (mm) = ({p0[0]:.4f}, {p0[1]:.4f}, {p0[2]:.4f})。参考姿态 (°) = {ori}。",
          f"- 参考首层 X {area[0]:.4f}…{area[1]:.4f}，Y {area[2]:.4f}…{area[3]:.4f} mm。",
          f"- H 包络 X {hull[0]:.4f}…{hull[1]:.4f}，Y {hull[2]:.4f}…{hull[3]:.4f} mm。Y 超出参考走线区域。",
          "- 进场沿用参考 T6 接近点，退场先抬升并返回参考 T6 离场点。跳过扫描后，开始和结束各有一处直接关节过渡。"]
    if info["g0"]:
        L.append(f"- 按备份核对了显式关节目标的软限位。G129 = {info['g0']['g129']:g}%，不能据此推算 TCP 峰速。")

    L += ["", "## 对照程序行号", "", "| 文件组 | 段 | N 起止 |", "|---|---|---|"]
    for group, label, first, last in info["rows"]:
        L.append(f"| {group} | {label} | N{first}–N{last} |")
    L += ["", "## 计时与差分复核", "",
          f"C0、C1、C2 各沿 X 往返 {ROUND_TRIPS} 次，单程 {LINE_L:g} mm。D0、D1、D2 使用相同的 XYZ 端点。"
          "D0 按 D1 的实际段速缩放时间，各段时长向上对齐到 0.0001 s。D1 和 D2 的 F 相同，只有 D2 开启 HSC。", "",
          "| 段 | 段数 | F 总和 (s) | 峰值段速 (mm/s) | 差分加速度峰值 (m/s²) | 差分加加速度峰值 (m/s³) | 实测 (ms) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for key in TIMER_IDS:
        v, a = info["checks"][key]
        s = info["sections"][key]
        L.append(f"| {key} | {len(s[2])} | {info['plan_t'][key]:.4f} | {v:.4f} | {a/1000:.5f} | {jerk_stats(*s)[2]:.2f} | |")
    L += ["", f"按输出后的 G93 段长和 F 秒数算段均速度，按相邻时间中点差算加速度，首尾按静止边界核对。"
          f"项目上限为 {V_MAX:g} mm/s、{ACC_LIMIT/1000:g} m/s²。G94 平移指令最高 {max(F_HULL,F_SLOW)/60:g} mm/s。"
          "合计时间一致不能证明路径和瞬时速度一致。请结合模式、倍率、实际位置和速度记录分析，避免仅凭总用时判断限速或加加速度。", "",
          "## 姿态对照与记录", "",
          "按 CBA 和工具 +Z 方向估算，作为照片对照。横移预测假设 TCP 在喷嘴轴线上，实际偏置待测。", "",
          f"| 姿态 | 预测方向 | 假设 TCP 在喷嘴前 {L_TCP:g} mm 时的横移 | 观察 |", "|---|---|---|---|"]
    for label, _, _, pose in info["poses"]:
        direction, move, _ = predict(ori, pose)
        L.append(f"| {label} {pose} | {direction} | {move} | |")
    L += ["", f"校准视角和标尺后，B± 横移差 Δ 对应的轴向偏距估计为 Δ / (2 sin {POSE_DEG:g}°)。"
          "保留参考姿态、A、B±、C 的图像及测量条件。", "",
          "| 项目 | 记录 |", "|---|---|", "| P0 喷嘴至板面距离、B± 横移差 (mm) | |",
          "| 控制器版本、有效刀具、实际模式与倍率 | |", "| 日志文件、Trace、报错行号和内容 | |", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="生成空跑程序(Trockenlauf): TCP、控制器计时、规划轨迹")
    ap.add_argument("--ref", default=REF_DEFAULT, required=REF_DEFAULT is None,
                    help="实验室的平板程序(读开头结尾、姿态、喷涂区); 不给就用环境变量 CS_LAB_REF_NC")
    ap.add_argument("--archive", default=ARCHIVE_DEFAULT,
                    help="控制柜备份(KUKA Archive all 解压后的文件夹), 可选; 不给就用环境变量 CS_CELL_ARCHIVE")
    ap.add_argument("--plan", default=PLAN_DEFAULT, help="喷嘴竖直的规划轨迹 *_traj.npy(cs_plan3d.py --vertical 的输出)")
    ap.add_argument("--out", required=True, help="输出目录; 程序放进它下面的子文件夹 <name>_max<最高速度>mm_s")
    ap.add_argument("--name", default="Trockenlauf_v4_2", help="版本名，默认 Trockenlauf_v4_2")
    args = ap.parse_args()
    require(re.fullmatch(r"Trockenlauf_[a-zA-Z0-9_]+", args.name), "请用 Trockenlauf_ 加字母、数字、下划线")
    ref = parse_reference(args.ref)
    arc = read_archive(args.archive)
    files, info = build(ref, os.path.abspath(args.plan), args.name, arc)
    read_name = args.name.replace("Trockenlauf", "Steuerung_lesen", 1)
    files[read_name + ".NC"] = read_program(read_name)[0]
    files[args.name + "_Protokoll.md"] = protocol(ref, info, args.name, read_name)
    v_prog = max(v for v, _ in info["checks"].values())
    out = Path(args.out) / f"{args.name}_max{v_prog:.0f}mm_s"
    # 不覆盖已复核的版本。先确认所有 NC 都能按 ASCII 编码。
    encoded = {fn: s.replace("\n", "\r\n").encode("ascii" if fn.endswith(".NC") else "utf-8")
               for fn, s in files.items()}
    out.mkdir(parents=True, exist_ok=False)
    for fn, data in encoded.items():
        dest = out / fn
        with dest.open("xb") as f:
            f.write(data)
        require(dest.read_bytes() == data, f"落盘检查失败 {fn}")
        print("->", dest)
    print(f"首层 {ref['passes']} 道，中心 Z {ref['layer_z']:.4f}，P0 {info['P0']}")
    for key in TIMER_IDS:
        v, a = info["checks"][key]
        print(f"{key}  {info['plan_t'][key]:.4f} s  {v:.4f} mm/s  {a/1000:.6f} m/s²")
    print("离线检查完成。未验证 BASE、TCP、G0 过渡、HSC 实际轨迹或设备状态。")


if __name__ == "__main__":
    main()

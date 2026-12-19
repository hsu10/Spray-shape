"""离线回归测试。设置 CS_LAB_REF_NC 和 CS_CELL_ARCHIVE 后再核对本机参考件。"""
from decimal import Decimal
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from plan3d import cs_nc_dryrun as nc


def active(text):
    return [s.split(";", 1)[0].strip() for s in text.splitlines()[1:] if s.split(";", 1)[0].strip()]


def units(value):
    """坐标和时间都换成 1/10000，复算时使用 Python 大整数。"""
    number = Decimal(value) * 10000
    if number != int(number):
        raise ValueError(value)
    return int(number)


class DryRunTests(unittest.TestCase):
    def test_multiple_layers_and_lift(self):
        points = np.array([[0, 0, 2], [100, 0, 2.1], [100, 1, 2.1], [0, 1, 2.]])
        layer = nc.first_layer(np.vstack((points, points + [0, 0, 1], [0, 1, 8])))
        self.assertEqual(layer["passes"], 2)
        self.assertAlmostEqual(layer["layer_z"], 2.05)
        with self.assertRaises(ValueError):
            nc.first_layer(points[:2])

    def test_old_c1_turn_rejected(self):
        # v4 的首个换向点，输出精度下约 2.0068 m/s²。
        p = np.array([[x, 0, 0] for x in (158.3692, 158.4866, 158.3866, 158.0866)])
        with self.assertRaisesRegex(ValueError, "加速度"):
            nc.check_section("C1", p[0], p[1:], np.array([.0108, .01, .01]), 0, [0, 200, -1, 1], 375)

    def test_tool_readback(self):
        text = nc.read_program("Steuerung_lesen_test")[0]
        codes = [s.split(" ", 1)[1] for s in active(text)]
        self.assertEqual([s for s in codes if not s.startswith(("#FILE NAME ", "#MSG SAVE "))], ["M30"])
        for var in ("WZ[6].KIN_PARAM", "WZ[1].KIN_PARAM", "TOTAL_KIN_OFFSET"):
            indices = re.findall(re.escape("V.G." + var) + r"\[(\d+)\]", text)
            self.assertEqual(list(map(int, indices)), list(range(70)))
        self.assertIn("V.G.T_AKT", text)
        self.assertIn(f'#FILE NAME [MSG="{nc.MSG_DIR}{nc.READ_FILE}"]', text)
        self.assertIn("V.G.D_AKT", text)

    def check_timed_blocks(self, text, keys):
        """按模态解析写入文件的 G93，独立于生成器的浮点检查。"""
        limits = {"C0": 200, "C1": 375, "C2": 500, "D0": 200, "D1": 500, "D2": 500}
        sections = {}
        running = False
        hsc = False
        xyz = None
        for line in active(text):
            command = line.split(" ", 1)[1]
            if command in ("#HSC ON", "#HSC OFF"):
                hsc = command.endswith(" ON")
            elif command == "G93":
                running = True
                path, times = [xyz], []
            elif command.startswith("G1 "):
                words = command.split()
                self.assertEqual(words[7:9], ["X1=0.0000", "X2=0.0000"])
                xyz = tuple(units(s[1:]) for s in words[1:4])
                if running:
                    path.append(xyz)
                    times.append(units(words[-1][1:]))
                else:
                    self.assertLessEqual(units(words[-1][1:]), 6000 * 10000)
            elif command == "G94" and running:
                running = False
                if len(times) == 1:
                    self.assertEqual(path[0], path[-1])
                    self.assertEqual(times, [30000])
                    continue
                key = keys[len(sections)]
                self.assertEqual(hsc, key == "D2")
                self.assertGreaterEqual(min(times), 50)
                self.assertIn(f"{key} Plan {sum(times)/10000:.4f} s", text)
                previous, dt = (0, 0, 0), 0
                for a, b, t in zip(path, path[1:], times):
                    delta = tuple(y-x for x, y in zip(a, b))
                    distance2 = sum(v*v for v in delta)
                    self.assertGreater(distance2, 0)
                    self.assertLessEqual(distance2, (limits[key]*t)**2)
                    if dt:
                        diff2 = sum((x*dt-y*t)**2 for x, y in zip(delta, previous))
                        self.assertLessEqual(20000**2 * diff2, (2000*t*dt*(t+dt))**2, key)
                    else:
                        self.assertLessEqual(20000**2 * distance2, (2000*t*t)**2)
                    previous, dt = delta, t
                self.assertLessEqual(20000**2 * distance2, (2000*dt*dt)**2)
                if key.startswith("C"):
                    self.assertEqual(path[0], path[-1])
                    self.assertEqual(sum(abs(a[0]-b[0]) for a, b in zip(path, path[1:])), 1200*10000)
                sections[key] = (path, times)
        self.assertEqual(list(sections), keys)
        return sections

    @unittest.skipUnless(os.getenv("CS_LAB_REF_NC") and os.getenv("CS_CELL_ARCHIVE"), "需要实验室平板 NC 和归档路径")
    def test_lab_files(self):
        with tempfile.TemporaryDirectory() as folder:
            cmd = [sys.executable, "-B", nc.__file__, "--out", folder]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
            root, = Path(folder).iterdir()
            result = {}
            self.assertEqual(len(list(root.glob("*.NC"))), 5)
            for group, keys in [("T1", ["C0", "D0"]), ("C1_D2", ["C1", "C2", "D1", "D2"])]:
                base = "Trockenlauf_v4_2_" + group
                raw = (root / (base + ".NC")).read_bytes()
                self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))
                text = raw.decode("ascii")
                plain = (root / (base + "_ohne_Timer.NC")).read_text("ascii")
                lines = active(text)
                self.assertEqual([s for s in lines if not re.search(r"#(TIMER|FILE|MSG)", s)], active(plain))
                self.assertNotRegex(text, r"#MACHINE|\bG91\b")
                self.assertIn(f'#FILE NAME [MSG="{nc.MSG_DIR}{nc.TIME_FILE}"]', text)
                self.assertEqual(re.findall(r"\bM\d+\b", "\n".join(lines)), ["M6", "M6", "M5", "M30"])
                self.assertTrue(lines[-1].endswith(" M30"))
                if group == "C1_D2":
                    self.assertIn("$IF V.E.REDUCED_SPEED_ACTIVE==FALSE", lines[0])
                    self.assertIn("$ENDIF", lines[-2])
                else:
                    self.assertNotIn("$", text)
                    self.assertNotIn("#HSC ON", text)
                result.update(self.check_timed_blocks(text, keys))
            self.assertEqual(result["D0"][0], result["D1"][0])
            self.assertEqual(result["D1"], result["D2"])
            self.assertTrue(all(a >= b for a, b in zip(result["D0"][1], result["D1"][1])))
            self.assertEqual(min(p[2] for p in result["D0"][0]), 1060000)
            self.assertEqual((root / "Steuerung_lesen_v4_2.NC").read_text("ascii"),
                             nc.read_program("Steuerung_lesen_v4_2")[0])
            self.assertIn("5.1386", (root / "Trockenlauf_v4_2_Protokoll.md").read_text("utf-8"))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

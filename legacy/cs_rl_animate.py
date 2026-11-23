"""
用训练好的 PPO 策略跑一条 episode, 把"涂层逐步长成目标半圆"的过程做成 GIF 动画。

用法:
  python cs_rl_animate.py                 # 用 cs_rl_ppo.zip
  python cs_rl_animate.py --model xxx.zip
输出: cs_rl_animation.gif
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from stable_baselines3 import PPO
from cs_rl_env import ColdSprayShapeEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(MODELS, "cs_rl_ppo.zip"))
    ap.add_argument("--out", default=os.path.join(OUT, "cs_rl_animation.gif"))
    ap.add_argument("--frame-every", type=int, default=3, help="每隔几步记录一帧")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()

    model = PPO.load(args.model)
    env = ColdSprayShapeEnv(max_steps=800, nozzle_r=2.0, dwell_max=5.0, orient_action_range=0.05)
    obs, _ = env.reset()

    x, _, target = env.get_profiles()
    frames = []            # (profile, nozzle_x, orient, step, rmse)
    done = False
    step = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        step += 1
        if step % args.frame_every == 0 or term or trunc:
            _, prof, _ = env.get_profiles()
            frames.append(
                (prof.copy(), float(action[0]) * env.x_range,
                 float(action[1]) * env.orient_range, step, info["rmse"])
            )
        done = term or trunc

    print(f"[anim] {len(frames)} frames, final rmse={frames[-1][4]:.5f} mm", flush=True)

    ymax = max(env.H, max(f[0].max() for f in frames)) * 1.15
    fig, ax = plt.subplots(figsize=(8, 4.5))

    def draw(k):
        ax.clear()
        prof, nx, orient, st, rmse = frames[k]
        ax.plot(x, target, "k--", lw=2, label="target (half-cylinder x-section)")
        ax.fill_between(x, prof, color="tab:blue", alpha=0.35)
        ax.plot(x, prof, color="tab:blue", lw=2, label="coating (RL)")
        # 画喷嘴位置与喷射方向
        ny = ymax * 0.9
        dx, dy = np.sin(orient), -np.cos(orient)   # 与代码朝向约定一致
        ax.scatter([nx], [ny], marker="v", s=120, color="red", zorder=5, label="nozzle")
        ax.arrow(nx, ny, dx * ymax * 0.25, dy * ymax * 0.25,
                 head_width=0.15, color="red", length_includes_head=True)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(0, ymax)
        ax.set_xlabel("X / mm"); ax.set_ylabel("coating height / mm")
        ax.set_title(f"Cold-spray RL: building a half-cylinder\nstep {st}/{env.max_steps}   rmse={rmse:.4f} mm")
        ax.legend(loc="upper right", fontsize=8)

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 // args.fps)
    anim.save(args.out, writer=PillowWriter(fps=args.fps))
    print(f"[anim] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

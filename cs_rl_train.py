import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import OUT, MODELS  # noqa: F401,E402  # 必须最先 import: 设置模块路径与工作目录

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback

from cs_rl_env import ColdSprayShapeEnv


class ProgressCallback(BaseCallback):
    """打印"每局结束时"的 rmse 均值(去掉局内锯齿, 真实反映收敛)。"""
    def __init__(self, log_every=10000):
        super().__init__()
        self.log_every = log_every
        self._next = log_every
        self._final_rmses = []  # 只收集"一局结束"那一步的 rmse

    def _on_step(self) -> bool:
        # 仅在 episode 结束(done)的那一步记录最终 rmse
        for info, done in zip(self.locals.get("infos", []), self.locals.get("dones", [])):
            if done and "rmse" in info:
                self._final_rmses.append(info["rmse"])
        if self.num_timesteps >= self._next:
            self._next += self.log_every
            msg = f"  steps={self.num_timesteps}"
            if self._final_rmses:
                # 最近一批已完成 episode 的最终 rmse 均值
                recent = self._final_rmses[-50:]
                msg += f"  episode-final rmse (mean of last {len(recent)})={np.mean(recent):.5f}"
            print(msg, flush=True)
        return True


# 细喷斑收官实验的统一环境配置
# orient 几乎锁死: 细喷斑下位置直接决定落点, 消除"站边缘斜喷"的局部最优
ENV_KW = dict(max_steps=800, nozzle_r=2.0, dwell_max=5.0, orient_action_range=0.05)


def make_env():
    return ColdSprayShapeEnv(curriculum_prob=0.5, **ENV_KW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=1000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--model-out", default=os.path.join(MODELS, "cs_rl_ppo.zip"))
    ap.add_argument("--plot-out", default=os.path.join(OUT, "cs_rl_result.png"))
    ap.add_argument("--device", default="auto", help="auto/cpu/cuda")
    args = ap.parse_args()

    def lr_schedule(progress_remaining):
        return progress_remaining * 3e-4

    venv = make_vec_env(make_env, n_envs=args.n_envs)
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=512,
        batch_size=2048,
        gamma=0.999,          # 长 episode, 高折扣
        gae_lambda=0.95,
        ent_coef=0.03,        # 加大探索, 避免"只从一侧喷"的局部最优
        learning_rate=lr_schedule,
        policy_kwargs=dict(net_arch=[256, 256]),
        device=args.device,
        verbose=0,
    )
    print(f"[train] PPO for {args.timesteps} timesteps on {args.n_envs} envs (device={model.device}) ...", flush=True)
    model.learn(total_timesteps=args.timesteps, callback=ProgressCallback())
    model.save(args.model_out)
    print(f"[train] saved model -> {args.model_out}", flush=True)


    eval_env = ColdSprayShapeEnv(**ENV_KW)
    obs, _ = eval_env.reset()
    done = False
    xs_actions = []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = eval_env.step(action)
        xs_actions.append(action[0] * eval_env.x_range)
        done = term or trunc
    x, prof, target = eval_env.get_profiles()
    print(f"[eval] final rmse = {info['rmse']:.5f} mm", flush=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(x, target, "k--", lw=2, label="target (half-cylinder x-section)")
    ax1.plot(x, prof, "b-", lw=2, label="RL result")
    ax1.fill_between(x, prof, alpha=0.2)
    ax1.set_xlabel("X / mm"); ax1.set_ylabel("coating height / mm")
    ax1.set_title(f"Coating profile vs target  (rmse={info['rmse']:.4f} mm)")
    ax1.legend()

    ax2.hist(xs_actions, bins=40)
    ax2.set_xlabel("nozzle x position / mm")
    ax2.set_ylabel("# of spray steps")
    ax2.set_title("Where the policy sprayed")

    fig.tight_layout()
    fig.savefig(args.plot_out, dpi=140)
    print(f"[eval] saved plot -> {args.plot_out}", flush=True)


if __name__ == "__main__":
    main()

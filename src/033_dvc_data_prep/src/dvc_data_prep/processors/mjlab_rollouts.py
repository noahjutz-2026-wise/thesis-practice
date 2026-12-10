"""Deterministic single-episode rollouts of the include_in_thesis seed runs.

For each of the 10 tagged wandb runs (seeds 60-69, 25K iterations): load the
final checkpoint (``model_24999.pt``), build the mjlab TRAIN env cfg (finite
``episode_length_s=10`` so a stalled policy still terminates via time_out;
``fallen``/``goal``/``jump`` end earlier), ``num_envs=1``, ``auto_reset=False``,
``device=cpu``, run the deterministic (mean) policy for exactly one episode
and record the task-defined ``ball_x`` / ``ball_y`` metrics (ball position w.r.t.
the board frame) at EVERY env step (10 ms control steps, 100 Hz).

Output: ``outs/mjlab_rollouts.json``.

This module is executed by the dvc stage with the mjlab project's venv python
(``../035_mjlab/.venv/bin/python``, run as a plain script — it imports nothing
from ``dvc_data_prep``) because the rollout needs mjlab / mujoco-warp / torch;
no mjlab dependency is added to this repo's environment.
"""

import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from deploy_mujoco_mjlab.labyrinth import metric_ball_pos_x, metric_ball_pos_y

# processors/ -> dvc_data_prep -> src -> 033_dvc_data_prep -> thesis-practice/src
MJLAB_ROOT = Path(__file__).parents[4] / "035_mjlab"
JSON_PATH = Path(__file__).parents[3] / "outs" / "mjlab_rollouts.json"

TASK_ID = "Labyrinth-Game-v0"
CKPT_ITER = 24999
DIGITS = 5

# seed -> (wandb run id tagged include_in_thesis, checkpoint timestamp dir)
RUNS = {
    60: ("qio9npou", "2026-12-08_15-56-07"),
    61: ("pm9pyo93", "2026-12-08_19-22-57"),
    62: ("6r2ffhyz", "2026-12-08_22-49-40"),
    63: ("mngg44wi", "2026-12-09_02-30-10"),
    64: ("e23ehx17", "2026-12-09_05-59-59"),
    65: ("emm2evag", "2026-12-09_09-54-31"),
    66: ("1enqt1c9", "2026-12-09_13-31-49"),
    67: ("84i3zubc", "2026-12-09_17-09-01"),
    68: ("v0z8fgbi", "2026-12-09_20-39-48"),
    69: ("mjc8scit", "2026-12-10_00-15-27"),
}


def _round(value: float) -> float:
    return round(value, DIGITS)


def rollout_data() -> dict:
    agent_cfg = load_rl_cfg(TASK_ID)
    env_cfg = load_env_cfg(TASK_ID)  # TRAIN cfg: finite time_out
    env_cfg.scene.num_envs = 1
    env_cfg.auto_reset = False  # keep the terminal state for the final sample
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    uw = env.unwrapped
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device="cpu")
    step_dt = uw.step_dt

    runs = []
    for seed, (wandb_id, ts) in sorted(RUNS.items()):
        ckpt = (
            MJLAB_ROOT / "scripts" / "logs" / "rsl_rl"
            / f"labyrinth_seed{seed}" / ts / f"model_{CKPT_ITER}.pt"
        )
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint missing: {ckpt}")
        runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cpu")
        policy = runner.get_inference_policy(device="cpu")

        series = {"t": [], "ball_x": [], "ball_y": []}
        obs, _ = env.reset()
        done = False
        reason = None
        step = 0
        with torch.no_grad():
            while not done:
                a = policy(obs)
                obs, _rew, dones, _extras = env.step(a)
                series["t"].append(_round(step * step_dt))
                series["ball_x"].append(_round(metric_ball_pos_x(uw).item()))
                series["ball_y"].append(_round(metric_ball_pos_y(uw).item()))
                done = bool(dones.any().item())
                if done:
                    tm = uw.termination_manager
                    reason = [
                        k
                        for k in ("fallen", "goal", "jump", "time_out")
                        if bool(tm.get_term(k).any().item())
                    ]
                step += 1

        runs.append(
            {
                "seed": seed,
                "wandb_run": wandb_id,
                "checkpoint": str(ckpt.relative_to(MJLAB_ROOT)),
                "steps": step,
                "duration_s": series["t"][-1],
                "termination": reason,
                "series": series,
            }
        )
        print(f"seed {seed}: {step} steps, {reason}")

    return {
        "task_id": TASK_ID,
        "checkpoint_iterations": CKPT_ITER,
        "episode_length_s": uw.cfg.episode_length_s,
        "step_dt_s": step_dt,
        "runs": runs,
    }


def main() -> None:
    data = rollout_data()
    os.makedirs(JSON_PATH.parent, exist_ok=True)
    with open(JSON_PATH, "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {JSON_PATH}: {len(data['runs'])} runs")


if __name__ == "__main__":
    main()

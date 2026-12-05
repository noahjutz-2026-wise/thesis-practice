"""W&B source for the mjlab simulation-training runs.

Only runs whose logged environment configuration matches the current
``deploy_mujoco_mjlab.labyrinth`` task ("Labyrinth-Game-v0") are selected;
earlier runs stem from superseded reward/observation designs.
"""

import wandb

ENTITY_PROJECT = "tjno/mjlab"

# Signature of the env_cfg in the current labyrinth.py: reward terms,
# termination terms, actor observation terms, episode length, decimation.
SIGNATURE = {
    "rewards": ("goal", "hole", "map", "time"),
    "terminations": ("fallen", "goal", "jump", "time_out"),
    "observations": (
        "ball_base_ang_vel",
        "ball_base_lin_vel",
        "board_base_ang_vel",
        "board_base_lin_vel",
        "board_joint_pos",
        "board_joint_vel",
        "board_projected_gravity",
        "last_action",
    ),
    "episode_length_s": 10,
    "decimation": 5,
}

METRICS = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Episode_Termination/goal",
    "Episode_Termination/fallen",
    "Episode_Termination/time_out",
    "Episode_Termination/jump",
    "Policy/mean_std",
    "Loss/entropy",
)


def _signature(run) -> dict:
    env = dict(run.config).get("env_cfg") or {}
    return {
        "rewards": tuple(sorted((env.get("rewards") or {}).keys())),
        "terminations": tuple(sorted((env.get("terminations") or {}).keys())),
        "observations": tuple(
            sorted(
                ((env.get("observations") or {}).get("actor") or {})
                .get("terms", {})
                .keys()
            )
        ),
        "episode_length_s": env.get("episode_length_s"),
        "decimation": env.get("decimation"),
    }


def select_runs() -> list:
    """Runs logged with the current labyrinth task configuration, oldest first."""
    api = wandb.Api()
    runs = [r for r in api.runs(ENTITY_PROJECT, per_page=3000) if _signature(r) == SIGNATURE]
    return sorted(runs, key=lambda r: r.created_at)


def _num(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if out != out else out  # drop NaN


def run_series(run) -> dict:
    """Per-iteration metric series of one run (rows with missing values dropped)."""
    history = run.history(samples=100_000, pandas=False)
    series = {"iteration": [], **{k: [] for k in METRICS}}
    for row in history:
        values = {k: _num(row.get(k)) for k in METRICS}
        if all(v is None for v in values.values()):
            continue
        series["iteration"].append(int(row["_step"]))
        for key, value in values.items():
            series[key].append(value)
    return series


def training_data() -> dict:
    """Processed training runs, downsampled for visualization."""
    train_cfg = None
    out = []
    for run in select_runs():
        cfg = dict(run.config).get("train_cfg") or {}
        train_cfg = train_cfg or {
            "num_envs": ((dict(run.config).get("env_cfg") or {}).get("scene") or {}).get("num_envs"),
            "num_steps_per_env": cfg.get("num_steps_per_env"),
            "seed": cfg.get("seed"),
            "learning_rate": (cfg.get("algorithm") or {}).get("learning_rate"),
            "actor_hidden_dims": (cfg.get("actor") or {}).get("hidden_dims"),
        }
        series = run_series(run)
        out.append(
            {
                "name": run.name,
                "created_at": run.created_at,
                "state": run.state,
                "seed": cfg.get("seed"),
                "iterations": len(series["iteration"]),
                "series": series,
            }
        )
    return {"config": train_cfg, "runs": out}

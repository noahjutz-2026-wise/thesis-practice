"""W&B source for the mjlab simulation-training runs.

The runs selected are the finished ones that carry the ``include_in_thesis``
tag, which marks the multi-seed set of one configuration. Runs that were
killed, crashed or failed are incomplete and are not data.

All selected runs share one configuration and differ only in their seed, so
they are labelled by that configuration rather than by their timestamp, and
their series are aggregated over runs as the median with its standard error
before being written out.
"""

import wandb

ENTITY_PROJECT = "tjno/mjlab"
TASK = "Labyrinth-Game-v0"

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

# Number of waypoints in the progress map; the last index bounds the path.
WAYPOINTS = 500

METRICS = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Episode_Reward/map",
    "Episode_Reward/goal",
    "Episode_Reward/hole",
    "Episode_Reward/time",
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


TAG = "include_in_thesis"


def select_runs() -> list:
    """Finished runs of the multi-seed set, oldest first."""
    api = wandb.Api()
    runs = [
        r
        for r in api.runs(ENTITY_PROJECT, per_page=3000)
        if r.state == "finished" and TAG in (r.tags or [])
    ]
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


def _label(run) -> dict:
    """Configuration that defines a run group, in place of its timestamp."""
    config = dict(run.config)
    env_cfg = config.get("env_cfg") or {}
    train_cfg = config.get("train_cfg") or {}
    return {
        "task": TASK,
        "algorithm": "PPO",
        "num_envs": (env_cfg.get("scene") or {}).get("num_envs"),
        "num_steps_per_env": train_cfg.get("num_steps_per_env"),
        "episode_length_s": env_cfg.get("episode_length_s"),
    }


def _aggregate(frames: list) -> dict:
    """Median and standard error of each metric over runs, aligned on iteration."""
    iterations = sorted({i for f in frames for i in f["iteration"]})
    lookups = [
        {k: dict(zip(f["iteration"], f[k])) for k in METRICS} for f in frames
    ]
    series = {"iteration": iterations}
    for key in METRICS:
        median, error = [], []
        for it in iterations:
            values = [
                lk[key][it] for lk in lookups
                if lk[key].get(it) is not None
            ]
            if not values:
                median.append(None)
                error.append(None)
                continue
            ordered = sorted(values)
            n = len(ordered)
            mid = n // 2
            med = ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
            if n > 1:
                mean = sum(ordered) / n
                var = sum((v - mean) ** 2 for v in ordered) / (n - 1)
                err = (var**0.5) / (n**0.5)
            else:
                err = 0.0
            median.append(med)
            error.append(err)
        series[key] = {"median": median, "se": error}
    return series


def training_data() -> dict:
    """Aggregated training series of all completed runs of one configuration."""
    runs = select_runs()
    if not runs:
        raise RuntimeError("no finished run matches the current task configuration")
    label = _label(runs[0])
    frames = [run_series(run) for run in runs]
    return {
        "label": label,
        "runs": len(runs),
        "waypoints": WAYPOINTS,
        "series": _aggregate(frames),
    }


def positions() -> list:
    """Ball positions (x, y) in the board frame, one per logged iteration.

    ``Episode_Metrics/ball_x`` and ``ball_y`` are the mean ball position of the
    episodes of an iteration, so each sample is the average position over all
    environments that terminated in that iteration.
    """
    points = []
    for run in select_runs():
        for row in run.history(samples=100_000, pandas=False):
            x = _num(row.get("Episode_Metrics/ball_x"))
            y = _num(row.get("Episode_Metrics/ball_y"))
            if x is None or y is None:
                continue
            points.append((x, y))
    return points

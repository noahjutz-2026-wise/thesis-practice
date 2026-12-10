"""Write the mjlab training metrics to ``outs/mjlab_training.json``.

The source aggregates the completed runs of one configuration. This processor
derives the quantities that the results chapter reports from the logged
metrics and downsamples the series (every ``STRIDE``-th logged iteration plus
the last point) to keep the file small and the Typst compile fast.

Derived quantities:

- ``progress_pct``: share of the path covered, from the map reward. mjlab logs
  ``Episode_Reward/*`` as the episode sum of a term, scaled by the step duration
  and divided by the maximum episode length, so the map reward equals the index
  gain multiplied by ``DT / EPISODE_S``. Multiplying it back yields the number of
  waypoints passed, which is expressed as a percentage of the ``WAYPOINTS - 1``
  steps that separate the first from the last waypoint.
- ``term_*``: shares of the episode terminations, normalized per iteration.
"""

import json
import os
from pathlib import Path

from dvc_data_prep.sources.get_mjlab import WAYPOINTS, training_data

JSON_PATH = Path(__file__).parents[3] / "outs" / "mjlab_training.json"
STRIDE = 50
DIGITS = 5
DT = 0.01  # control step: decimation 5 at a simulation timestep of 2 ms
EPISODE_S = 10

TERMINATIONS = ("goal", "fallen", "time_out", "jump")


def _round(value):
    return None if value is None else round(value, DIGITS)


def _scale(band: dict, factor: float) -> dict:
    return {
        stat: [None if v is None else v * factor for v in values]
        for stat, values in band.items()
    }


def _shares(series: dict) -> dict:
    """Termination shares per iteration, from the per-iteration rates."""
    totals = []
    for i in range(len(series["iteration"])):
        totals.append(
            sum(
                series[f"Episode_Termination/{t}"]["median"][i] or 0
                for t in TERMINATIONS
            )
        )
    shares = {}
    for t in TERMINATIONS:
        values = series[f"Episode_Termination/{t}"]["median"]
        shares[f"term_{t}"] = [
            None if total == 0 else value / total
            for value, total in zip(values, totals)
        ]
    return shares


def main():
    data = training_data()
    series = data["series"]

    out = {
        "label": data["label"],
        "runs": data["runs"],
        "waypoints": data["waypoints"],
        "iteration": series["iteration"],
        "return": series["Train/mean_reward"],
        "map_reward": series["Episode_Reward/map"],
        "progress_pct": _scale(
            series["Episode_Reward/map"],
            EPISODE_S / DT * 100 / (WAYPOINTS - 1),
        ),
        "episode_length": series["Train/mean_episode_length"],
        "goal_reward": series["Episode_Reward/goal"],
        "policy_std": series["Policy/mean_std"],
        "entropy": series["Loss/entropy"],
        **{k: {"median": v, "se": [None] * len(v)} for k, v in _shares(series).items()},
    }

    n = len(out["iteration"])
    keep = list(range(0, n, STRIDE))
    if keep[-1] != n - 1:
        keep.append(n - 1)

    def cut(value):
        if isinstance(value, list):
            return [cut(value[i]) for i in keep]
        if isinstance(value, dict):
            return {k: cut(v) for k, v in value.items()}
        return _round(value)

    result = {k: cut(v) if k != "label" else v for k, v in out.items()}
    os.makedirs(JSON_PATH.parent, exist_ok=True)
    with open(JSON_PATH, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {JSON_PATH}: {data['runs']} runs, {len(keep)} iterations")


if __name__ == "__main__":
    main()

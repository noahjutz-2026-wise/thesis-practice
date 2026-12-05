"""Write the mjlab training metrics to ``outs/mjlab_training.json``.

The series are downsampled (every ``STRIDE``-th logged iteration plus the last
point) to keep the file small and the Typst compile fast.
"""

import json
import os
from pathlib import Path

from dvc_data_prep.sources.get_mjlab import training_data

JSON_PATH = Path(__file__).parents[3] / "outs" / "mjlab_training.json"
STRIDE = 5
DIGITS = 5


def _round(value):
    return None if value is None else round(value, DIGITS)


def main():
    data = training_data()
    for run in data["runs"]:
        series = run["series"]
        n = len(series["iteration"])
        keep = list(range(0, n, STRIDE))
        if keep[-1] != n - 1:
            keep.append(n - 1)
        run["series"] = {
            key: [_round(values[i]) if key != "iteration" else values[i] for i in keep]
            for key, values in series.items()
        }
    os.makedirs(JSON_PATH.parent, exist_ok=True)
    with open(JSON_PATH, "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {JSON_PATH}: {len(data['runs'])} runs")


if __name__ == "__main__":
    main()

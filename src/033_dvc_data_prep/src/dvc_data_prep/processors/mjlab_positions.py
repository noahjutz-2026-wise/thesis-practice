"""Write the distribution of ball positions to ``outs/mjlab_positions.npz``.

The board is discretized into square cells, and the number of samples per cell
is stored together with the cell edges. Cell indices follow the board frame,
with the origin at the center of the board.
"""

from pathlib import Path

import numpy as np

from dvc_data_prep.sources.get_mjlab import positions

NPZ_PATH = Path(__file__).parents[3] / "outs" / "mjlab_positions.npz"

BOARD_X = 0.290
BOARD_Y = 0.245
CELL = 0.010


def main():
    points = np.asarray(positions())
    nx = int(round(BOARD_X / CELL))
    ny = int(round(BOARD_Y / CELL))
    hist, x_edges, y_edges = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=(nx, ny),
        range=((-BOARD_X / 2, BOARD_X / 2), (-BOARD_Y / 2, BOARD_Y / 2)),
    )
    NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        NPZ_PATH,
        hist=hist.T,
        x_edges=x_edges,
        y_edges=y_edges,
        samples=np.array([len(points)]),
    )
    print(f"wrote {NPZ_PATH}: {len(points)} samples in {nx} x {ny} cells")


if __name__ == "__main__":
    main()

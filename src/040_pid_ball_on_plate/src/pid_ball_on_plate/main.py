import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

MUJOCO_XML = Path(__file__).parents[3] / "704_backend_mujoco/export.xml"


def ball_in_board_frame(m, d, board_bid, ball_bid):
    R = d.xmat[board_bid].reshape(3, 3)
    return R.T @ (d.xpos[ball_bid] - d.xpos[board_bid])


def step(m, d, board_bid, ball_bid):
    p = ball_in_board_frame(m, d, board_bid, ball_bid)
    with np.printoptions(precision=2, suppress=True):
        print(p)
    # d.ctrl = [math.sin(time.time()), math.cos(time.time())]


def main():
    m = mujoco.MjModel.from_xml_path(str(MUJOCO_XML))
    d = mujoco.MjData(m)

    board_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "board")
    ball_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")

    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            step_start = time.time()
            step(m, d, board_bid, ball_bid)
            mujoco.mj_step(m, d)
            viewer.sync()
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()

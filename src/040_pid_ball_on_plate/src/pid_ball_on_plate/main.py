import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

MUJOCO_XML = Path(__file__).parents[3] / "704_backend_mujoco/export.xml"

# Relationship between axes and ball:
# Rotation around x -> move toward -y
# Rotation around y -> move toward x


def pid_fn(Kp, Ki, Kd):
    I = 0
    prev_error = 0

    def pid(target, measured, dt):
        nonlocal I, prev_error
        error = target - measured
        P = error
        I += error * dt
        D = (error - prev_error) / dt
        u = Kp * P + Ki * I + Kd * D
        prev_error = error
        return u

    return pid


def ball_in_board_frame(m, d, board_bid, ball_bid):
    R = d.xmat[board_bid].reshape(3, 3)
    return R.T @ (d.xpos[ball_bid] - d.xpos[board_bid])


def step(m, d, board_bid, ball_bid, pid_y):
    pos = ball_in_board_frame(m, d, board_bid, ball_bid)
    measured_x = pos[0]
    target_x = 0
    dt = m.opt.timestep

    a_y = pid_y(target_x, measured_x, dt)

    d.ctrl = [0, a_y]


def main():
    m = mujoco.MjModel.from_xml_path(str(MUJOCO_XML))
    d = mujoco.MjData(m)

    board_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "board")
    ball_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")

    pid_y = pid_fn(1, 0, 0)

    dof = m.body_dofadr[ball_bid]
    d.qvel[dof + 3 + 1] = 10

    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            step_start = time.time()
            step(m, d, board_bid, ball_bid, pid_y)
            mujoco.mj_step(m, d)
            viewer.sync()
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()

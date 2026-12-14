import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

MUJOCO_XML = Path(__file__).parents[3] / "704_backend_mujoco/export.xml"
LAYOUT_JSON = (
    Path(__file__).parents[3]
    / "706_maze_build123d/src/labyrinth_game_cad/layouts/cyberrunner_hard_layout.json"
)

# Relationship between axes and ball:
# Rotation around x -> move toward -y
# Rotation around y -> move toward x


def pattern_circle(t):
    t *= 0.5
    return np.array([math.cos(t), math.sin(t)]) * 0.5


def pattern_maze_layout_fn():
    speed = 0.001
    with open(LAYOUT_JSON) as f:
        data = json.load(f)

    pts = data["waypoints"]
    pts = np.array(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]  # arc length at each vertex
    s /= s[-1]

    t0 = time.time() * speed % 1

    def lerp_path(d):
        pt = np.array([np.interp(d, s, pts[:, 0]), np.interp(d, s, pts[:, 1])])
        return pt

    def pattern_maze_layout(t):
        x = -t0 + t * speed % 1
        print(x)
        return lerp_path(x)

    return pattern_maze_layout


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


def step(m, d, board_bid, ball_bid, pid_x, pid_y, pattern):
    t = time.time()
    pos = ball_in_board_frame(m, d, board_bid, ball_bid)
    measured_x = pos[0]
    measured_y = pos[1]
    target_x, target_y = list(pattern(t))
    dt = m.opt.timestep

    a_x = pid_x(target_y, measured_y, dt)
    a_y = pid_y(target_x, measured_x, dt)

    d.ctrl = [a_x, a_y]


def main():
    m = mujoco.MjModel.from_xml_path(str(MUJOCO_XML))
    d = mujoco.MjData(m)

    board_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "board")
    ball_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")

    Kp = 2
    Ki = 2.5
    Kd = 1.5
    pid_y = pid_fn(Kp, Ki, Kd)
    pid_x = pid_fn(-Kp, -Ki, -Kd)

    dof = m.body_dofadr[ball_bid]
    d.qvel[dof + 3 + 1] = 10

    pattern_maze_layout = pattern_maze_layout_fn()

    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            step_start = time.time()
            step(m, d, board_bid, ball_bid, pid_x, pid_y, pattern_maze_layout)
            mujoco.mj_step(m, d)
            viewer.sync()
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()

import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

MUJOCO_XML = Path(__file__).parents[3] / "704_backend_mujoco/export.xml"


def step(m, d):
    d.ctrl = [math.sin(time.time()), math.cos(time.time())]


def main():
    m = mujoco.MjModel.from_xml_path(str(MUJOCO_XML))
    d = mujoco.MjData(m)

    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            step_start = time.time()
            step(m, d)
            mujoco.mj_step(m, d)
            viewer.sync()
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()

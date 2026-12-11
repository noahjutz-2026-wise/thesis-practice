import mujoco


def scene() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()

    board = spec.worldbody.add_body(name="board")
    board.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[1, 1, 0.01],
        solref=[0.005, 1],
        mass=0.5,
    )

    ball = spec.worldbody.add_body(name="ball")
    ball.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=0.01,
        pos=[0, 0, 0.015],
        mass=0.001,
        solref=[0.005, 1],
    )
    ball.add_freejoint()

    board.add_joint(
        name="joint_x",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1, 0, 0],
        # limited=True,
        # range=[-10, 10],
        # frictionloss=0.1,
        damping=0.2,
        stiffness=1,
    )

    board.add_joint(
        name="joint_y",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        # limited=True,
        # range=[-10, 10],
        # frictionloss=0.1,
        damping=0.2,
        stiffness=5,
    )

    return spec

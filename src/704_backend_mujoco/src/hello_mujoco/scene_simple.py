import mujoco


def scene() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()

    board = spec.worldbody.add_body(name="board")
    board.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[1, 1, 0.01],
        solref=[0.01, 1],
        mass=0.1,
    )

    ball = spec.worldbody.add_body(name="ball")
    ball.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=0.02,
        pos=[0, 0, 0.02],
        mass=0.01,
        solref=[0.01, 1],
    )
    ball.add_freejoint()

    board.add_joint(
        name="joint_x",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1, 0, 0],
        limited=True,
        range=[-10, 10],
        damping=2,
        stiffness=5,
    )

    board.add_joint(
        name="joint_y",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        limited=True,
        range=[-10, 10],
        damping=2,
        stiffness=5,
    )

    for ax in ("x", "y"):
        kp = 1
        kv = 0
        spec.add_actuator(
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            name=f"motor_{ax}",
            target=f"joint_{ax}",
            ctrlrange=[-1, 1],
            gainprm=[kp] + [0] * 9,
            biasprm=[0, -kp, -kv] + [0] * 7,
        )

    return spec

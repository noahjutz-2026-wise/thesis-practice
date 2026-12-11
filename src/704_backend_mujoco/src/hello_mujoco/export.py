# from hello_mujoco.scene import scene
from hello_mujoco.scene_simple import scene


def export():
    s = scene()
    with open("export.xml", "w") as f:
        f.write(s.to_xml())

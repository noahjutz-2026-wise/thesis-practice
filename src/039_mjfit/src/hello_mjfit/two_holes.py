"""A 60 x 40 mm plate with two 10 mm holes: one box, both holes, one call.

Two boxes would not work: each box would cover the other's hole.  The two
``circle()`` outlines go into a single ``triangulate(box, holes)`` instead,
whose triangles are already convex prisms for MuJoCo.

Run: uv run python two_holes.py
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from mjfit import _mjcf as mj
from mjfit import _polygon as pg
from mjfit import shapes

box, r = shapes.rect(0.060, 0.040), 0.005
holes = [shapes.circle(r, center=(-0.015, 0.0)), shapes.circle(r, center=(0.015, 0.0))]
pieces = pg.triangulate(box, holes)  # one box minus both holes

model = mj.Model("two_holes")
model.contact_defaults(friction=1.0, condim=4)
model.standalone(timestep=0.002, floor=True, floor_size=0.2, light_pos=(0.1, 0.1, 0.3))
meshes = mj.Meshes(model, None)
body = ET.SubElement(
    model.section("worldbody"),
    "body",
    name="plate",
    childclass=mj.CLASS,
    pos="0 0 0.001",
)
for k, piece in enumerate(pieces):
    ET.SubElement(
        body,
        "geom",
        name=f"plate_{k}",
        type="mesh",
        mesh=meshes.prism(f"plate_{k}", piece, -0.001, 0.001),
    )

mujoco.MjModel.from_xml_string(model.to_xml())
centres = np.array([[-0.015, 0.0], [0.015, 0.0]])
assert not any(pg.points_inside(p, centres).any() for p in pieces), "a hole is covered"
print(
    f"{len(pieces)} convex pieces, "
    f"{sum(abs(pg.signed_area(p)) for p in pieces) * 1e4:.2f} cm2, both holes open"
)

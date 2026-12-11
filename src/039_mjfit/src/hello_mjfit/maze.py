"""The CyberRunner maze (706_maze_build123d) rebuilt with mjfit.

The build123d model has three prismatic parts: a 2 mm floor plate with 40
through holes, an outer wall ring (7.5 mm wide, 22 mm tall) and the inner
walls (5 mm wide, 6 mm tall boxes traced along the layout lines).  Fillets
are omitted, as is build123d's ``trace`` corner rounding (it sweeps a
rectangular pen, so each wall is a box).

mjfit's public generators describe a plate with exactly one hole (plus
optional islands).  The multi-hole board is therefore built from mjfit's
polygon kernel: a plate is already emitted as a set of convex prisms, and
``_polygon.triangulate(outer, holes)`` takes an arbitrary hole list.  That is
the same code path ``mjfit.peg`` uses for a single hole.
"""
from __future__ import annotations

import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")       # headless offscreen rendering

import mujoco
import numpy as np

import mjfit
from mjfit import _mjcf as mj
from mjfit import _polygon as pg
from mjfit import shapes

REPO = Path(__file__).resolve().parents[3]          # practice/src
LAYOUTS = REPO / "706_maze_build123d/src/labyrinth_game_cad/layouts"

WIDTH = 0.290               # m
LENGTH = 0.245
HEIGHT = 0.022
OUTER_WALL_WIDTH = 0.0075
WALL_WIDTH = 0.005
WALL_HEIGHT = 0.006
HOLE_RADIUS = 0.0155 / 2
FLOOR_THICKNESS = 0.002
MAX_ERROR = shapes.MAX_ERROR     # 1e-4 m, three orders below the hole diameter

FLOOR_RGBA = "0.929 0.796 0.624 1"
WALL_RGBA = "0.388 0.141 0.0 1"
BALL_RGBA = "0.122 0.58 1 1"
BALL_RADIUS = 0.007


# ---------------------------------------------------------------- geometry ---

def load_layout(name: str = "hard") -> dict:
    """One of the cyberrunner_<name>_layout.json files, in meters."""
    return json.loads((LAYOUTS / f"cyberrunner_{name}_layout.json").read_text())


def board_outline() -> np.ndarray:
    return shapes.rect(WIDTH, LENGTH)


def floor_holes(layout: dict) -> list[np.ndarray]:
    return [shapes.circle(HOLE_RADIUS, max_error=MAX_ERROR, center=tuple(xy))
            for xy in layout["holes"]]


def outer_wall_pieces() -> list[np.ndarray]:
    """The 290 x 245 ring, i.e. the board minus the 275 x 230 inner rectangle."""
    inner = shapes.rect(WIDTH - 2 * OUTER_WALL_WIDTH, LENGTH - 2 * OUTER_WALL_WIDTH)
    return pg.triangulate(board_outline(), [inner])


def inner_wall_pieces(layout: dict) -> list[np.ndarray]:
    """One box per layout line: ``trace(line, line_width)`` with a flat pen."""
    boxes = []
    for a, b, x in layout["walls_v"]:
        boxes.append(shapes.rect(WALL_WIDTH, abs(b - a), center=(x, (a + b) / 2)))
    for a, b, y in layout["walls_h"]:
        boxes.append(shapes.rect(abs(b - a), WALL_WIDTH, center=((a + b) / 2, y)))
    return boxes


def merge_convex(pieces: list[np.ndarray]) -> list[np.ndarray]:
    """Fuse neighbours whose union is still convex, to cut the geom count.

    Two pieces are merged only when the convex hull of their vertices has
    exactly their combined area, i.e. the union adds no area and no overlap.
    """
    polys = [np.asarray(p, dtype=float) for p in pieces]
    while True:
        edges: dict[tuple, int] = {}
        for i, p in enumerate(polys):
            for j in range(len(p)):
                a, b = p[j], p[(j + 1) % len(p)]
                edges[(round(a[0], 12), round(a[1], 12),
                       round(b[0], 12), round(b[1], 12))] = i
        used: dict[int, int] = {}
        out: list[np.ndarray] = []
        for i, p in enumerate(polys):
            if i in used:
                continue
            partner = None
            for j in range(len(p)):
                a, b = p[j], p[(j + 1) % len(p)]
                k = edges.get((round(b[0], 12), round(b[1], 12),
                               round(a[0], 12), round(a[1], 12)))
                if k is not None and k > i and k not in used:
                    partner = k
                    break
            if partner is None:
                out.append(p)
                continue
            q = polys[partner]
            hull = pg.convex_hull(np.vstack([p, q]))
            if math.isclose(abs(pg.signed_area(hull)),
                            abs(pg.signed_area(p)) + abs(pg.signed_area(q)),
                            rel_tol=1e-9, abs_tol=1e-14):
                out.append(hull)
                used[i] = used[partner] = 1
            else:
                out.append(p)
        if len(out) == len(polys):
            return out
        polys = out


# ------------------------------------------------------------------- MJCF ---

def _body(worldbody, meshes, name, pieces, z0, z1, rgba, density=1000.0):
    """One rigid body holding one convex prism per piece."""
    body = ET.SubElement(worldbody, "body", name=name, childclass=mj.CLASS,
                         pos=mj.vec((0.0, 0.0, (z0 + z1) / 2)))
    for k, piece in enumerate(pieces):
        geom_name = f"{name}_{k}"
        mesh = meshes.prism(geom_name, piece, -(z1 - z0) / 2, (z1 - z0) / 2)
        ET.SubElement(body, "geom", name=geom_name, type="mesh", mesh=mesh,
                      rgba=rgba, density=mj.num(density))
    return body


def maze_xml(layout: dict, *, ball: bool = True, timestep: float = 0.002) -> str:
    """The three CAD parts as one runnable MJCF document."""
    model = mj.Model("cyberrunner_maze")
    model.contact_defaults(friction=1.0, condim=4)
    model.standalone(timestep=timestep, floor=False, floor_size=1.0,
                     light_pos=(0.25, 0.25, 0.5))
    meshes = mj.Meshes(model, None)
    wb = model.section("worldbody")

    # A plane below the board so a ball that falls through a hole lands on it.
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "class": mj.CLASS,
                               "pos": "0 0 -0.05", "size": "0.6 0.6 0.01",
                               "rgba": "0.92 0.92 0.92 1"})

    _body(wb, meshes, "floor",
          merge_convex(pg.triangulate(board_outline(), floor_holes(layout))),
          -FLOOR_THICKNESS, 0.0, FLOOR_RGBA)
    _body(wb, meshes, "outer", merge_convex(outer_wall_pieces()), 0.0, HEIGHT, FLOOR_RGBA)
    _body(wb, meshes, "walls", inner_wall_pieces(layout), 0.0, WALL_HEIGHT, WALL_RGBA)

    if ball:
        start = pick_hole(layout, (0.0, 0.0))
        body = ET.SubElement(wb, "body", name="ball", childclass=mj.CLASS,
                             pos=mj.vec((*start, 0.02)))
        ET.SubElement(body, "freejoint", name="ball_free")
        ET.SubElement(body, "geom", name="ball", type="sphere",
                      size=mj.num(BALL_RADIUS), mass="0.005",
                      rgba=BALL_RGBA, condim="6", friction="1 0.005 0.0001")
    return model.to_xml()


def pick_hole(layout: dict, target) -> np.ndarray:
    """The hole centre nearest ``target``."""
    holes = np.asarray(layout["holes"], dtype=float)
    return holes[np.argmin(np.linalg.norm(holes - np.asarray(target), axis=1))]


def solid_point(layout: dict) -> np.ndarray:
    """A point of the board far enough from every hole for the ball to rest."""
    rng = np.random.default_rng(1)
    centres = np.asarray(layout["holes"], dtype=float)
    lo = np.array([-WIDTH / 2, -LENGTH / 2]) + OUTER_WALL_WIDTH + 0.01
    hi = np.array([WIDTH / 2, LENGTH / 2]) - OUTER_WALL_WIDTH - 0.01
    for _ in range(20):
        pts = rng.uniform(lo, hi, size=(20000, 2))
        clearance = np.min(np.linalg.norm(pts[:, None, :] - centres[None], axis=2),
                           axis=1) - HOLE_RADIUS
        k = int(np.argmax(clearance))
        if clearance[k] > BALL_RADIUS:
            return pts[k]
    raise RuntimeError("no point of the board is clear of the holes")


def single_hole_xml(layout: dict) -> str:
    """What mjfit's public API offers out of the box: one hole per plate.

    ``hole`` is one layout hole and ``plate`` the board rectangle, so the
    result is the full board with exactly one opening.
    """
    return mjfit.peg(hole=dict(type="circle", radius=HOLE_RADIUS),
                     plate=board_outline().tolist(),
                     plate_thickness=FLOOR_THICKNESS,
                     include_peg=False, center=False,
                     standalone=False, min_rim=1e-4)


# ------------------------------------------------------------- validation ---

def check_pieces(outer, holes, pieces, label):
    """Area, convexity and coverage checks for one prismatic part."""
    expected = abs(pg.signed_area(outer)) - sum(abs(pg.signed_area(h)) for h in holes)
    total = sum(abs(pg.signed_area(p)) for p in pieces)
    assert math.isclose(total, expected, rel_tol=1e-9), (label, total, expected)
    for p in pieces:
        assert pg.is_convex(p), f"{label}: piece is not convex"
        assert pg.min_rim(outer, p) >= -1e-9, f"{label}: piece leaves the outline"

    # every sample point is either covered once or inside a hole, never twice
    rng = np.random.default_rng(0)
    lo, hi = outer.min(axis=0), outer.max(axis=0)
    pts = rng.uniform(lo, hi, size=(4000, 2))
    hits = np.zeros(len(pts), dtype=int)
    for p in pieces:
        hits += pg.points_inside(p, pts)
    in_hole = np.zeros(len(pts), dtype=bool)
    for h in holes:
        in_hole |= pg.points_inside(h, pts)
    bad = (hits > 1) | ((hits == 0) & ~in_hole) | ((hits == 1) & in_hole)
    assert not bad.any(), f"{label}: {bad.sum()} sample points are wrong"
    return total, len(pieces)


def simulate(xml: str, *, drop=None, seconds: float = 2.5) -> np.ndarray:
    """Run the model, optionally releasing the ball at ``drop`` (x, y)."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    if drop is not None:
        adr = model.jnt_qposadr[model.body("ball").jntadr[0]]
        data.qpos[adr:adr + 3] = [drop[0], drop[1], 0.02]
        data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return data.xpos[model.body("ball").id].copy()


def render(xml: str, path: Path, *, seconds: float = 1.5) -> bool:
    """Save a PNG of the scene; False if this sandbox has no OpenGL."""
    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        for _ in range(int(seconds / model.opt.timestep)):
            mujoco.mj_step(model, data)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = (0.0, 0.0, 0.005)
        cam.distance = 0.62
        cam.elevation = -55
        cam.azimuth = 35
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            # shadow mapping of ~700 convex prisms speckles the ground plane
            renderer.scene.flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = 0
            renderer.update_scene(data, camera=cam)
            image = renderer.render()
    except Exception as exc:                                # pragma: no cover
        print(f"render skipped: {type(exc).__name__}: {exc}")
        return False
    path.write_bytes(png(image))
    return True


def png(image: np.ndarray) -> bytes:
    """Minimal PNG writer (RGB uint8), so no image library is needed."""
    import struct
    import zlib
    h, w, _ = image.shape
    raw = b"".join(b"\x00" + image[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# -------------------------------------------------------------------- main ---

def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    name = argv[0] if argv else "hard"
    out = Path(__file__).resolve().parents[2]
    layout = load_layout(name)
    xml = maze_xml(layout)
    (out / "maze.xml").write_text(xml)
    (out / "maze_single_hole.xml").write_text(single_hole_xml(layout))

    holes = floor_holes(layout)
    board_area, board_pieces = check_pieces(
        board_outline(), holes,
        merge_convex(pg.triangulate(board_outline(), holes)), "floor")
    ring_outer = board_outline()
    ring_inner = shapes.rect(WIDTH - 2 * OUTER_WALL_WIDTH, LENGTH - 2 * OUTER_WALL_WIDTH)
    ring_area, ring_pieces = check_pieces(ring_outer, [ring_inner],
                                          merge_convex(outer_wall_pieces()), "outer")
    walls = inner_wall_pieces(layout)
    for box in walls:
        assert pg.is_convex(box)
    wall_area = sum(abs(pg.signed_area(b)) for b in walls)

    model = mujoco.MjModel.from_xml_string(xml)
    print(f"layout {name}: {len(layout['holes'])} holes, "
          f"{len(layout['walls_h']) + len(layout['walls_v'])} wall segments")
    print(f"  floor  {board_area * 1e4:8.2f} cm2  in {board_pieces:4d} convex prisms")
    print(f"  outer  {ring_area * 1e4:8.2f} cm2  in {ring_pieces:4d} convex prisms")
    print(f"  walls  {wall_area * 1e4:8.2f} cm2  in {len(walls):4d} boxes")
    print(f"  compiled: {model.ngeom} geoms, {model.nmesh} meshes, "
          f"{model.nbody} bodies")

    fell = simulate(xml, drop=pick_hole(layout, (0.0, 0.0)))
    stayed = simulate(xml, drop=solid_point(layout))
    print(f"  ball dropped over a hole   -> z = {fell[2]:+.4f} m "
          f"({'fell through' if fell[2] < -0.02 else 'BLOCKED'})")
    print(f"  ball dropped on solid area -> z = {stayed[2]:+.4f} m "
          f"({'rests on board' if stayed[2] > 0.0 else 'FELL THROUGH'})")
    if render(xml, out / "maze_render.png"):
        print(f"  render: {out / 'maze_render.png'}")


if __name__ == "__main__":
    main()

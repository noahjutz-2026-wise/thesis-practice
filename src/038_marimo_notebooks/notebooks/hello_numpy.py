import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Progress Grid Lookup Table
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inputs
    """)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    from pathlib import Path
    import json
    import matplotlib.pyplot as plt
    import altair as alt
    import pandas as pd
    import math
    import cv2
    import jax
    import jax.numpy as jnp

    return Path, alt, jax, json, math, mo, np, pd


@app.cell
def _():
    import utils

    return (utils,)


@app.cell
def _(Path, json):
    LAYOUT_XML = Path(__file__).parents[2] / "706_maze_build123d/src/labyrinth_game_cad/layouts/cyberrunner_hard_layout.json"
    with open(LAYOUT_XML, "r") as _f:
        layout = json.load(_f)
    return (layout,)


@app.cell
def _(layout, np):
    # Wall points (N, 2, 2)
    wh = np.array(layout["walls_h"])
    wv = np.array(layout["walls_v"])

    wh = wh[:, [[0, 2], [1, 2]]]
    wv = wv[:, [[2, 0], [2, 1]]]
    w = np.concat([wh, wv])
    # 0: N
    # 1: 2 (start/end)
    # 2: 2 (x/y)

    w0 = w[:, 0]
    wv = w[:, 1] - w[:, 0]

    # Waypoints (N, 2)
    wp = np.array(layout["waypoints"])

    # Holes

    h = np.array(layout["holes"])
    w.shape
    return h, w0, wp, wv


@app.cell
def _():
    # Maze Layout
    X = 290 / 1000 # mm to m
    Y = 245 / 1000 # mm to m
    HOLE_D = 10.5 / 1000
    return HOLE_D, X, Y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Meshgrid (Linspace)
    """)


@app.cell
def _(X, Y, alt, mo, np, pd):
    _x = np.linspace(-X/2, X/2, 50)
    _y = np.linspace(-Y/2, Y/2, 50)

    _xv, _yv = np.meshgrid(_x, _y)
    _z = _xv
    _df = pd.DataFrame({'x': _xv.ravel(), 'y': _yv.ravel(), 'z': _z.ravel()})

    _chart = alt.Chart(_df).mark_rect().encode(
        x=alt.X('x:O').axis(values=_df['x'][::5]),
        y=alt.Y('y:O').axis(values=_df['y'][::500]),
        color='z'
    ).properties(    
        width=300,
        height=300
    )
    mo.ui.altair_chart(_chart)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interpolated Waypoints
    """)


@app.cell
def _(np, wp):
    # Interpolated Waypoints
    _M = 500
    _s = np.diff(wp, axis=0)
    _s = np.linalg.norm(_s, axis=-1)
    _s = np.cumsum(_s)
    _s = np.pad(_s, (1, 0))

    _t = np.linspace(0, _s[-1], _M)
    _x = np.interp(_t, _s, wp[:, 0])
    _y = np.interp(_t, _s, wp[:, 1])
    wp_interp = np.stack([_x, _y], axis=-1)
    return (wp_interp,)


@app.cell(hide_code=True)
def _(X, Y, alt, mo, np, pd, wp_interp):
    _df = pd.DataFrame(wp_interp, columns=["x", "y"])
    _df["i"] = np.arange(len(_df))
    _chart = alt.Chart(_df).mark_circle().encode(
        x='x', y='y', color='i'
    ).properties(
        width=X * 2000,
        height=Y * 2000
    )
    mo.ui.altair_chart(_chart)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Naive Lookup Grid
    """)


@app.cell
def _(X, Y, math, np):
    cell = 0.001 # m
    origin = np.array([-X/2, -Y/2])
    shape = (math.ceil(X / cell), math.ceil(Y / cell))
    return cell, origin, shape


@app.cell
def _(cell, np, origin, shape):
    _x = origin[0] + (np.arange(shape[0]) + 0.5) * cell
    _y = origin[1] + (np.arange(shape[1]) + 0.5) * cell
    xv, yv = np.meshgrid(_x, _y, indexing='ij')
    return xv, yv


@app.cell
def _(np, wp_interp, xv, yv):
    P = np.stack([xv, yv], axis=-1)
    _v = P[..., np.newaxis, :]
    _v = _v - wp_interp
    _d = np.linalg.norm(_v, axis=-1)

    map_naive = _d.argmin(axis=-1)
    map_naive.shape
    return P, map_naive


@app.cell(hide_code=True)
def _(X, Y, alt, map_naive, mo, pd, xv, yv):
    _m = map_naive[:, ::-1]
    _df = pd.DataFrame({'x': xv.ravel(), 'y': yv.ravel(), 'z': _m.ravel()})

    _chart = alt.Chart(_df).mark_rect().encode(
        x=alt.X('x:O').axis(labels=False),
        y=alt.Y('y:O').axis(labels=False),
        color='z'
    ).properties(
        width=X * 2000,
        height=Y * 2000
    )
    mo.ui.altair_chart(_chart)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Direction Vector Map
    """)


@app.cell
def _(P, mo, np, wp_interp):
    # construct vector map
    _v = P[..., np.newaxis, :]
    _res = wp_interp - _v
    _norm = np.linalg.norm(_res, axis=-1, keepdims=True)
    _res /= _norm

    # reduce
    _idx = np.argmin(_norm, axis=-2, keepdims=True)
    _img = np.take_along_axis(_res, _idx, axis=2)[:, :, 0, :]

    # normal map
    # _img = _res[:, :, 250, :]
    _img = np.pad(_img, {-1: (0, 1)}, constant_values=1)
    _img = _img * 0.5 + 1
    mo.image(_img)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Filter Visible Waypoints
    """)


@app.cell
def _(HOLE_D, h, np, w0, wv):
    # Holes
    _a = np.linspace(0, 2 * np.pi, 13)                              # 13 angles, the last equals the first
    _ring = HOLE_D * np.stack([np.cos(_a), np.sin(_a)], axis=-1)    # (13,2) unit-circle offsets scaled by radius
    _pts = h[:, None, :] + _ring                                    # (N,13,2) polygon vertices per circle
    _hl = np.stack([_pts[:, :-1], _pts[:, 1:]], axis=2).reshape(-1, 2, 2)   # (N*12,2,2)

    hl0 = _hl[..., 0, :]
    hlv = _hl[..., 1, :] - _hl[..., 0, :]

    segs_0 = np.concat([w0, hl0])
    segs_v = np.concat([wv, hlv])
    return segs_0, segs_v


@app.cell
def _(jax):
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    @jax.jit
    def wv_intersect(v, w, v0, w0):
        q = w0 - v0
    
        d = cross(v, w)

        s = cross(q, w) / d 
        t = cross(q, v) / d

        return ((s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)).any(-1)

    return (wv_intersect,)


@app.cell
def _(P, np, segs_0, segs_v, wp_interp, wv_intersect):
    _v0 = P[..., np.newaxis, :]
    _v = wp_interp - _v0

    _w0 = segs_0 # hl0 
    _w = segs_v # hlv

    inters = wv_intersect(
        _v[..., np.newaxis, :],
        _w,
        _v0[..., np.newaxis, :],
        _w0
    )

    _norm = np.linalg.norm(_v, axis=-1)

    norm = np.where(inters, np.inf, _norm)
    norm.shape
    return (norm,)


@app.cell
def _(norm, np):
    _dmin = norm.min(axis=-1)
    _invalid = np.isinf(_dmin)

    _map = norm.argmin(axis=-1).astype(float)    # argmin returns ints, which can't hold NaN
    _map[_invalid] = np.nan
    map_walled = _map
    _map.shape
    return (map_walled,)


@app.cell(hide_code=True)
def _(X, Y, alt, cell, map_walled, mo, np, pd, utils, wp_interp, xv, yv):
    mo.ui.altair_chart(utils.plot_map(np, pd, alt, map_walled, xv, yv, cell, X, Y, wp=wp_interp))


@app.cell
def _(map_walled, np):
    np.savez("value_map.npz", map_walled)


if __name__ == "__main__":
    app.run()

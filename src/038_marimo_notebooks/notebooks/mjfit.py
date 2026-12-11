import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import mjfit
    import altair as alt
    import pandas as pd
    import marimo as mo
    import shapely


@app.cell(hide_code=True)
def _():
    _c = mjfit.shapes.circle(radius=1, center=(-2, 0), n=60)
    _c2 = mjfit.shapes.circle(radius=1, center=(2, 0), n=16)
    _box = mjfit.shapes.rect(width=8, height=8, center=(0, 0))
    _tris = mjfit._polygon.triangulate(_box, [_c, _c2])
    _tris = [
        pd.DataFrame(t, columns=["x", "y"])
        .assign(name=i)
        .reset_index(names="order")
        for i, t in enumerate(_tris)
    ]
    _df = pd.concat(
        [
            pd.DataFrame(_c, columns=["x", "y"])
            .assign(name="a")
            .reset_index(names="order"),
            pd.DataFrame(_c2, columns=["x", "y"])
            .assign(name="b")
            .reset_index(names="order"),
            pd.DataFrame(_box, columns=["x", "y"])
            .assign(name="box1")
            .reset_index(names="order"),
        ],
    )

    _chart = (
        alt.Chart(pd.concat(_tris))
        .mark_line(interpolate="linear-closed")
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-5, 5])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-5, 5])),
            order="order:Q",
            detail="name:N",
        )
    )

    mo.vstack(
        [
            mo.md("## mjfit circle"),
            mo.ui.altair_chart(_chart),
        ]
    )


@app.cell
def _():
    outer = shapely.box(-4, -4, 4, 4)
    c1 = shapely.Point(-2, 0).buffer(1, quad_segs=15)
    c2 = shapely.Point(2, 0).buffer(1, quad_segs=2)
    tris = shapely.constrained_delaunay_triangles(outer.difference(c1).difference(c2))
    tris


if __name__ == "__main__":
    app.run()

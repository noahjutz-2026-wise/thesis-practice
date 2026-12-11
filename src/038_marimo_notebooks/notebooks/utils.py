import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.function
def plot_map(
    np,
    pd,
    alt,
    values, xv, yv, cell, X, Y, wp=None, segs=None,
             title="waypoint index", scale=2000):
    """Heatmap of `values` on the (xv, yv) grid, with optional waypoint dots and line segments.

    values: (W,H) array, NaN cells are drawn as invalid (grey)
    xv, yv: (W,H) cell-centre coordinates
    cell:   cell edge length
    X, Y:   full extent of the map in x and y
    wp:     optional (M,2) points drawn as dots coloured by index
    segs:   optional (K,2,2) start/end segments drawn as black lines
    """
    xs = alt.Scale(domain=[-X / 2, X / 2], nice=False)
    ys = alt.Scale(domain=[-Y / 2, Y / 2], nice=False)
    hide = alt.Axis(labels=False)

    x, y = xv.ravel(), yv.ravel()
    hm = pd.DataFrame({
        "x0": x - cell / 2, "x1": x + cell / 2,
        "y0": y - cell / 2, "y1": y + cell / 2,
        "z": values.ravel(),
    })
    layers = [alt.Chart(hm).mark_rect().encode(
        x=alt.X("x0:Q", scale=xs, axis=hide), x2="x1:Q",
        y=alt.Y("y0:Q", scale=ys, axis=hide), y2="y1:Q",
        color=alt.Color("z:Q", title=title),
    )]

    if wp is not None:
        dots = pd.DataFrame(wp, columns=["x", "y"])
        dots["i"] = np.arange(len(dots))
        layers.append(alt.Chart(dots).mark_circle(
            size=20, stroke="white", strokeWidth=0.5
        ).encode(
            x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys),
            color=alt.Color("i:Q", title="dot index"),
        ))

    if segs is not None:
        sg = pd.DataFrame({
            "x": segs[:, 0, 0], "y": segs[:, 0, 1],
            "x2": segs[:, 1, 0], "y2": segs[:, 1, 1],
        })
        layers.append(alt.Chart(sg).mark_rule(color="black").encode(
            x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys),
            x2="x2:Q", y2="y2:Q",
        ))

    return alt.layer(*layers).resolve_scale(color="independent").properties(
        width=X * scale, height=Y * scale
    )


if __name__ == "__main__":
    app.run()

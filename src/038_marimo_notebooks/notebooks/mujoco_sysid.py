import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import numpy as np
    from ahrs.filters import Madgwick
    from scipy.spatial.transform import Rotation as R
    import pandas as pd
    import altair as alt

    RECORDINGS_PATH = Path(__file__).parents[2] / "705_backend_real/sysid_data"
    RECORDING_LATEST = max(RECORDINGS_PATH.glob("*"))
    return Madgwick, R, RECORDING_LATEST, alt, np, pd


@app.cell
def _(RECORDING_LATEST, data, np):
    with open(RECORDING_LATEST, "rb") as f:
        _data = np.load(f)
        sensor, action = data.values()

    print(sensor.shape)
    print(action.shape)
    return action, sensor


@app.cell
def _(Madgwick, R, np, sensor):
    acc = sensor[:, :3]
    gyr = sensor[:, 3:]

    acc[:, 2] *= -1

    madgwick = Madgwick(gyr=gyr, acc=acc, frequency=200.0)

    quats_xyzw = np.roll(madgwick.Q, -1, axis=1)
    rot = R.from_quat(quats_xyzw).as_euler('xyz', degrees=False)
    rot
    return (rot,)


@app.cell(hide_code=True)
def _(action, alt, np, pd, rot):
    _data = np.concat([action, rot], axis=-1)
    _df = pd.DataFrame(_data, columns=["ax", "ay", "rx", "ry", "rz"]).reset_index(names="t")
    _df_long = _df.melt(id_vars="t", var_name="channel", value_name="value")
    _df_long

    cols = ["ax", "ay", "rx", "ry", "rz"]
    charts = [
        alt.Chart(_df_long[_df_long["channel"] == c])
        .mark_rect()
        .encode(
            x=alt.X("t:O", axis=None if c != cols[-1] else alt.Axis()),
            y=alt.Y("channel:N", title=None),
            color="value:Q",
        )
        .properties(width=700, height=30)
        for c in cols
    ]

    alt.vconcat(*charts, spacing=2).resolve_scale(color="independent")


@app.cell
def _(pd, rot):
    print(pd.DataFrame(rot, columns=["rx", "ry", "rz"]).describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T.round(3).to_string())


if __name__ == "__main__":
    app.run()

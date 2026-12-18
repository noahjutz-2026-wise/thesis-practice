import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import cv2
    from pathlib import Path
    import numpy as np
    import marimo as mo
    from functools import partial
    import manim

    IMG_PATH = Path.home() / "Documents/stuff/sappz/cr/topdown_imgs/brio.jpg"
    MARKER_PATH = Path(__file__).parents[2] / "025_opencv/markers.csv"
    CALIB_PATH = Path(__file__).parents[2] / "025_opencv/calibration.yaml"

    HSV_BOUNDS = ((49, 128, 108), (136, 255, 255))

    rng = np.random.default_rng(49)
    return (
        CALIB_PATH,
        HSV_BOUNDS,
        IMG_PATH,
        MARKER_PATH,
        cv2,
        mo,
        np,
        partial,
        rng,
    )


@app.cell
def _(cv2, np):
    def build_detector():
        d = 15
        params = cv2.SimpleBlobDetector.Params()
        params.filterByColor = False
        area = np.pi * (d / 2) ** 2
        params.filterByArea = True
        params.minArea = area * 0.5
        params.maxArea = area * 1.5
        params.filterByCircularity = True
        params.minCircularity = 0.1
        params.filterByInertia = True
        params.minInertiaRatio = 0.1
        params.filterByConvexity = True
        params.minConvexity = 0.1

        return cv2.SimpleBlobDetector.create(params)

    return (build_detector,)


@app.cell
def _(cv2, np):
    def arrange_subrects(_patches):
        _size = _patches[0].shape[0]
        _gap = 10
        _rows = 4
        _cols = 4
        _dst = cv2.Mat(
            np.full(
                (
                    _size * _rows + _gap * (_rows - 1),
                    _size * _cols + _gap * (_cols - 1),
                    4,
                ),
                255,
                dtype=np.uint8,
            )
        )
        _layout = [
            (0, 2),
            (3, 2),
            (3, 1),
            (0, 1),
            (1, 3),
            (2, 3),
            (2, 0),
            (1, 0),
        ]

        for _patch, _cell in zip(_patches, _layout):
            _x, _y = _cell
            _x *= _size + _gap
            _y *= _size + _gap
            _xs = slice(_x, _x + _size)
            _ys = slice(_y, _y + _size)
            _dst[_ys, _xs, :-1] = _patch
            _dst[_ys, _xs, -1] = 255
        return _dst

    return (arrange_subrects,)


@app.cell
def _(CALIB_PATH, IMG_PATH, MARKER_PATH, cv2, mo, np, rng):
    im = cv2.imread(IMG_PATH)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    markers = np.loadtxt(MARKER_PATH, delimiter=",")
    scale_factor = np.array([1280 / 640, 720 / 400])
    _noise_bounds = 25
    _noise = rng.integers(-_noise_bounds, _noise_bounds + 1, size=(8, 2))
    print(_noise)
    markers *= scale_factor
    markers += _noise

    calib = cv2.FileStorage(CALIB_PATH, cv2.FILE_STORAGE_READ)
    K = calib.getNode("camera_matrix").mat()
    D = calib.getNode("distortion_coefficients").mat()
    w = calib.getNode("image_width").real()
    w = int(w)
    h = calib.getNode("image_height").real()
    h = int(h)
    calib.release()
    calib = [K, D, w, h]

    newCameraMatrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K, D, (w, h), np.eye(3), balance=0.0
    )
    mapx, mapy = cv2.fisheye.initUndistortRectifyMap(
        K,
        D,
        np.eye(3, dtype=np.float64),
        newCameraMatrix,
        (1280, 720),
        cv2.CV_32FC1,
    )

    mo.vstack(
        [
            mo.md("## Inputs"),
            mo.image(im, width=500),
            mo.plain_text(str(markers)),
            calib,
        ]
    )
    return D, K, im, mapx, mapy, markers, newCameraMatrix


@app.cell
def _(HSV_BOUNDS, cv2, im, mo):
    _im = im.copy()
    _im = cv2.GaussianBlur(_im, (5, 5), 0)
    _im = cv2.cvtColor(_im, cv2.COLOR_RGB2HSV)
    _im = cv2.inRange(_im, *HSV_BOUNDS)
    im_prep = _im
    mo.vstack([mo.md("## Preprocess"), mo.image(_im, width=500)])
    return (im_prep,)


@app.cell
def _(cv2, im_prep, markers, mo):
    _im = im_prep.copy()
    _im = cv2.cvtColor(_im, cv2.COLOR_GRAY2RGB)
    for _i, _pos in enumerate(markers):
        _xy = tuple(int(p) for p in _pos)
        cv2.putText(
            _im, str(_i), _xy, cv2.FONT_HERSHEY_COMPLEX, 1.5, (255, 0, 0)
        )
        cv2.drawMarker(_im, _xy, (255, 0, 0), thickness=4)

    mo.vstack([mo.md("## Markers"), mo.image(_im, width=500)])


@app.cell
def _(arrange_subrects, cv2, im_prep, markers, mo, partial):
    _im = im_prep.copy()
    _im = cv2.cvtColor(_im, cv2.COLOR_GRAY2RGB)
    _patches = []
    _size = 100
    for _i, _pos in enumerate(markers):
        _xy = tuple(int(p) for p in _pos)
        _m = cv2.getRectSubPix(_im, (_size, _size), _xy)
        _patches.append(_m)

    _imgs = [img for img in map(partial(mo.image, width=50), _patches)]

    _dst = arrange_subrects(_patches)

    subimgs = _patches
    subimgs_grid = _dst

    mo.vstack(
        [
            mo.md("## SubRects"),
            # mo.hstack(_imgs[:4], justify="start"),
            # mo.hstack(_imgs[4:], justify="start"),
            mo.image(_dst, width=200),
        ],
    )
    return subimgs, subimgs_grid


@app.cell
def _(
    arrange_subrects,
    build_detector,
    cv2,
    markers,
    mo,
    np,
    subimgs,
    subimgs_grid,
):
    _im = subimgs_grid.copy()
    _patches = [p.copy() for p in subimgs]
    _patches2 = [p.copy() for p in subimgs]

    _det = build_detector()

    _imgpts = map(_det.detect, _patches)
    _imgpts = [i for i in _imgpts]

    for _patch, _patch2, _pts in zip(_patches, _patches2, _imgpts):
        _kp = _pts[0]
        _xy = tuple(map(int, _kp.pt))
        cv2.circle(
            _patch,
            center=_xy,
            radius=int(_kp.size),
            color=(255, 0, 0),
            thickness=3,
        )
        cv2.arrowedLine(
            _patch2,
            (50, 50),
            _xy,
            (255, 0, 0),
            3,
            tipLength=0.5,
        )

    _imgpts_err = np.array([p[0].pt for p in _imgpts]) - 50
    _estimate = markers + _imgpts_err
    estimate = _estimate

    mo.vstack(
        [
            mo.md("## SimpleBlobDetector"),
            mo.hstack(
                [
                    mo.image(arrange_subrects(_patches), width=200),
                    mo.image(arrange_subrects(_patches2), width=200),
                ],
                justify="start",
            ),
            # imgpts
        ]
    )
    return (estimate,)


@app.cell
def _(cv2, estimate, im_prep, mo):
    _im = im_prep.copy()
    _im = cv2.cvtColor(_im, cv2.COLOR_GRAY2RGB)

    for _est in estimate:
        cv2.drawMarker(_im, tuple(map(int, _est)), (255, 0, 0), thickness=4)

    mo.image(_im, width=500)


@app.cell
def _(D, K, cv2, estimate, im, mapx, mapy, mo, newCameraMatrix, np):
    _im = im.copy()
    _im = cv2.addWeighted(_im, 0.2, np.full_like(_im, 255), 0.8, 0)
    # _im = cv2.cvtColor(_im, cv2.COLOR_GRAY2RGB)
    _est = np.asarray(estimate, dtype=np.float64).reshape(-1, 1, 2)

    _im = cv2.remap(_im, mapx, mapy, interpolation=cv2.INTER_LINEAR)
    _est = cv2.fisheye.undistortPoints(
        _est, K, D, R=np.eye(3), P=newCameraMatrix
    )

    for _e in _est[:4]:
        cv2.drawMarker(_im, tuple(map(int, _e[0])), (255, 0, 0), thickness=4)
    for _e in _est[4:]:
        cv2.drawMarker(_im, tuple(map(int, _e[0])), (0, 0, 255), thickness=4)

    mo.vstack(
        [
            mo.md("## Undistort"),
            mo.image(_im, width=500),
        ]
    )


@app.cell
def _(im, mo, np):
    def _fig():
        from manim import (
            ThreeDScene,
            ThreeDAxes,
            Line3D,
            DEGREES,
            RED,
            tempconfig,
            ImageMobject,
        RIGHT
        )

        class Lines3D(ThreeDScene):
            def construct(self):
                self.set_camera_orientation(phi=70 * DEGREES, theta=30 * DEGREES)
                img = ImageMobject(np.uint8(im))  # or a file path
                img.height = 3
                img.rotate(90 * DEGREES, axis=RIGHT)      # lay it flat or stand it upright
                img.move_to([0, 0, 1])
    
                self.add(ThreeDAxes(), img, Line3D([0, 0, 0], [2, 2, 2], color=RED))

        with tempconfig({}):
            scene = Lines3D()
            scene.construct()
            scene.renderer.update_frame(scene)
            return scene.renderer.get_frame()

    mo.image(_fig())


if __name__ == "__main__":
    app.run()

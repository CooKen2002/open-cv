"""Config, kiểm tra điểm, GUI, weights, cân bằng sáng, mất tín hiệu."""
import copy
import time

import cv2
import numpy as np
from synth import RES, rig_data

from surround_view import simple_gui, utils
from surround_view.birdview import BirdView, compute_weights
from surround_view.param_settings import DEFAULT_RIG
from surround_view.projection import POINT_LABELS, check_points
from surround_view.rig import Rig, RigError
from surround_view.sources import LiveStream, ResolutionError, fit_resolution


def fails(fn, *args, error=RigError):
    try:
        fn(*args)
    except error:
        return True
    return False


# ---------------- config ----------------
def test_default_layout_matches_v01():
    lay = Rig(copy.deepcopy(DEFAULT_RIG), "x").layout
    assert (lay.total_w, lay.total_h, lay.xl, lay.xr, lay.yt, lay.yb) == (2025, 2850, 630, 1395, 630, 2220)
    assert lay.project_keypoints["left"] == [(600, 0), (2250, 0), (600, 600), (2250, 600)]


def test_bad_configs_rejected():
    for change in ({"px_per_cm": 0}, {"px_per_cm": float("nan")}, {"car_area_cm": [100, -5]},
                   {"inn_shift_cm": {k: 200 for k in ("front", "back", "left", "right")}},
                   {"shift_cm": {"front": 100}}, {"square_cm": 900}, {"chess_grid": [8, 2]},
                   {"source": {"type": "live", "front": 0}}, {"source": {"type": "abc"}},
                   {"camera": {"fisheye": "yes", "resolution": [10, 10]}}, {"override": {"top": {}}}):
        assert fails(Rig, {**copy.deepcopy(DEFAULT_RIG), **change}, "x"), change


def test_undistort_follows_camera_type():
    data = rig_data("x", fisheye=True, override={"back": {"fisheye": False}, "left": {"undistort": False}})
    cams = Rig(data, "x").cameras
    assert [cams[n].undistort for n in ("front", "back", "left", "right")] == [True, False, False, True]


def test_resolution():
    img = np.zeros((1074, 2340, 3), np.uint8)
    assert fit_resolution(img, (1170, 537), "a").shape[:2] == (537, 1170)
    assert fails(fit_resolution, img, (1280, 720), "a", error=ResolutionError)


# ---------------- 4 điểm ----------------
GOOD = [(400, 200), (880, 200), (200, 600), (1080, 600)]


def test_check_points():
    assert check_points(GOOD, RES) == []
    bad = {"thieu": [GOOD[0], None, GOOD[2], GOOD[3]], "trung": [GOOD[0], GOOD[1], GOOD[0], GOOD[1]],
           "nguoc trai phai": [GOOD[1], GOOD[0], GOOD[3], GOOD[2]],
           "nguoc xa gan": [GOOD[2], GOOD[3], GOOD[0], GOOD[1]],
           "thang hang": [(100, 100), (200, 200), (150, 150), (250, 250)],
           "lom": [(400, 200), (880, 200), (600, 210), (620, 600)],
           "nho": [(400, 200), (420, 200), (400, 220), (420, 220)], "nan": [(np.nan, 1)] + GOOD[1:]}
    for what, pts in bad.items():
        assert check_points(pts, RES), what


def make_gui(points=None, states=None):
    simple_gui.cv2.imshow = lambda *a: None
    return simple_gui.PointSelector(np.zeros((720, 1280, 3), np.uint8), "t", POINT_LABELS, points, states,
                                    validate=lambda p: check_points(p, RES))


def click(gui, p, to=None):
    x, y = gui.to_screen(p)
    gui.onclick(cv2.EVENT_LBUTTONDOWN, x, y, cv2.EVENT_FLAG_LBUTTON, None)
    if to is not None:
        x, y = gui.to_screen(to)
        gui.onclick(cv2.EVENT_MOUSEMOVE, x, y, cv2.EVENT_FLAG_LBUTTON, None)
    gui.onclick(cv2.EVENT_LBUTTONUP, x, y, 0, None)


def test_gui_fills_missing_points():
    gui = make_gui([(400.25, 200.75), None, None, (1080, 600)], ["auto"] * 4)
    assert gui.on_key(13) is None and "thieu diem" in gui.message
    click(gui, GOOD[1])                     # vào ô trống đầu tiên = 1
    click(gui, (-100, 650))                 # ngoài khung hình
    assert gui.states == ["auto", "manual", "estimated", "auto"]
    assert np.allclose(gui.points[2], (-100, 650), atol=1.5)
    click(gui, (400, 200))                  # chỉ bấm, không kéo -> giữ nguyên số lẻ
    assert gui.points[0] == (400.25, 200.75) and gui.states[0] == "auto"
    assert gui.on_key(13) == "ok"


def test_gui_drag_delete_and_reject():
    gui = make_gui(GOOD, ["auto"] * 4)
    click(gui, GOOD[0], to=(450, 250))
    assert np.allclose(gui.points[0], (450, 250), atol=1.5) and gui.states[0] == "manual"
    gui.on_key(ord("1"))
    gui.on_key(ord("d"))
    assert gui.points[1] is None and gui.points[3] is not None
    click(gui, (300, 300))                  # đặt sai bên
    assert gui.on_key(13) is None and gui.message
    assert gui.on_key(ord("c")) is None and gui.on_key(ord("q")) == "cancel"


# ---------------- weights ----------------
def test_weights_never_crash_or_nan():
    rng = np.random.default_rng(1)
    for _ in range(300):
        masks = []
        for _ in range(2):
            m = np.zeros((60, 60), np.uint8)
            cv2.fillPoly(m, [rng.integers(0, 60, (4, 2)).astype(np.int32)], 255)
            masks.append(m)
        G, *_ = utils.get_weight_mask_matrix(*masks)
        assert np.isfinite(G).all() and G.min() >= 0 and G.max() <= 1


def test_asymmetric_and_fractional_layout():
    data = rig_data("x", shift={"front": 90.5, "back": 61.3, "left": 70.7, "right": 100}, square=None, car=(187.5, 251.3))
    lay = Rig(data, "x").layout
    cover = {}
    for n, (w, h) in lay.project_shapes.items():
        cover[n] = np.full((h, w) if n in ("front", "back") else (w, h), 255, np.uint8)
    res = compute_weights(lay, cover)
    view = BirdView(lay, {c: r["G"] for c, r in res.items()}, {c: r["overlap"] for c, r in res.items()})
    frames = {n: np.full((*c.shape, 3), 90, np.uint8) for n, c in cover.items()}
    assert view.process(frames).shape == (lay.total_h, lay.total_w, 3)


# ---------------- cân bằng sáng, mất cam ----------------
def small_view(levels):
    lay = Rig(rig_data("x", shift=60, square=None, car=(80, 120), px=1), "x").layout
    shape = {n: (h, w) if n in ("front", "back") else (w, h) for n, (w, h) in lay.project_shapes.items()}
    cover = {n: np.full(s, 255, np.uint8) for n, s in shape.items()}
    res = compute_weights(lay, cover)
    view = BirdView(lay, {c: np.full_like(r["G"], 0.5) for c, r in res.items()},
                    {c: r["overlap"] for c, r in res.items()})
    return lay, view, {n: np.full((*shape[n], 3), levels[n], np.uint8) for n in shape}


def test_gain_is_monotonic():
    g = [utils.soft_gain(x) for x in np.linspace(0.05, 10, 200)]
    assert all(b >= a for a, b in zip(g, g[1:])) and min(g) >= 0.5 and max(g) <= 2.0


def test_dark_camera_gets_brighter():
    _, view, frames = small_view({"front": 30, "back": 120, "left": 120, "right": 120})
    out = view.balance_luminance(frames)
    assert out["front"].mean() > 45, out["front"].mean()


def test_result_does_not_depend_on_previous_frame():
    _, view, frames = small_view({"front": 80, "back": 120, "left": 100, "right": 90})
    first = view.process(frames)
    assert np.array_equal(first, view.process(frames)) and np.array_equal(first, view.process(frames))


def test_lost_camera():
    lay, view, frames = small_view({"front": 100, "back": 100, "left": 100, "right": 100})
    out = view.process({**frames, "front": None}, luminance=False, white_balance=False)
    assert (lay.region(out, "FL") == 100).all() and (lay.region(out, "FR") == 100).all()    # cam trái/phải thay
    front = lay.region(out, "F")
    assert not (front == 100).all(axis=2).any() and (front[..., 2] == 255).any()            # chữ báo đỏ
    out = view.process({**frames, "front": None, "left": None})
    assert (lay.region(out, "FL") == 0).all()
    assert view.process(dict.fromkeys(frames)).shape == out.shape                             # mất cả 4


class FakeCapture(object):
    """Cho 5 khung hình rồi mất tín hiệu."""

    def __init__(self):
        self.left = 5

    def read(self):
        time.sleep(0.01)
        self.left -= 1
        return self.left >= 0, np.zeros((720, 1280, 3), np.uint8)

    def release(self):
        pass


def test_live_stream_reconnects():
    opened = []

    def opener(source, resolution):
        opened.append(source)
        return None if len(opened) == 2 else FakeCapture()      # lần 2 mở không được

    s = LiveStream("front", RES, 0, opener, retry_after=0.1)
    try:
        s.wait_ready(2)
        states, end = [], time.monotonic() + 3
        while time.monotonic() < end and len(opened) < 4:
            states.append(s.read() is not None)
            time.sleep(0.005)
        assert len(opened) >= 4 and True in states and False in states
    finally:
        s.close()


def test_live_stream_drops_stale_frame():
    class Frozen(FakeCapture):
        def read(self):
            if self.left < 5:
                time.sleep(0.6)         # cam treo
            self.left -= 1
            return True, np.zeros((720, 1280, 3), np.uint8)

    s = LiveStream("front", RES, 0, lambda *a: Frozen(), stale_after=0.2)
    try:
        s.wait_ready(2)
        time.sleep(0.4)
        assert s.read() is None
    finally:
        s.close()

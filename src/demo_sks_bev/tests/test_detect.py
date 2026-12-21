"""Detect ô đen trên cam ảo: điểm nào trả về cũng phải đúng, không chắc thì phải là None."""
import cv2
import numpy as np
from synth import RES, Cam, World, rig_data, true_points

from find_corners.black_squares import detect_black_squares
from surround_view.rig import Rig

MAX_ERROR = 3.0     # px


def check(cam, squares=("FL", "FR", "BL", "BR"), paint=None):
    data = rig_data("x")
    world, rig = World(data, squares=squares), Rig(data, "x")
    img = cam.render(world)
    if paint:
        paint(img)
    det, truth = detect_black_squares(img), true_points(rig, world, cam)
    for i, p in enumerate(det.points):
        if p is not None:
            err = np.linalg.norm(np.array(p) - truth[i])
            assert err < MAX_ERROR, (cam.name, cam.height, i, p, truth[i], det.message)
    inside = [10 < x < RES[0] - 10 and 10 < y < RES[1] - 10 for x, y in truth]
    return det, inside


def test_many_views():
    found = visible = 0
    for name in ("front", "left"):
        for height in (60, 80, 100, 130, 160, 200):
            for pitch in (20, 30, 40, 50):
                for yaw in (0, 15):
                    det, inside = check(Cam(name, height, pitch, yaw, f=300))
                    found += det.n_found
                    visible += sum(inside)
    print(f"  {found}/{visible} điểm trong khung hình được tìm thấy, không điểm nào sai")
    assert found > 0.75 * visible


def test_full_view_gets_all_points():
    det, _ = check(Cam("front", 200, 50, f=300))
    assert det.n_found == 4 and det.squares["left"] is not None and det.squares["right"] is not None


def test_only_one_square():
    det, _ = check(Cam("front", 120, 45, f=300), squares=("FR",))
    assert det.points[0] is None and det.points[2] is None and det.points[1] is not None


def test_no_square():
    det, _ = check(Cam("front", 120, 45, f=300), squares=())
    assert det.n_found == 0


def test_square_cut_by_bottom_edge():
    # cam nhìn cao hơn: góc gần xe rơi ra ngoài khung hình, góc xa vẫn phải thấy
    det, inside = check(Cam("front", 100, 30, f=400))
    assert inside == [True, True, False, False]
    assert det.points[0] is not None and det.points[1] is not None and det.points[2] is None


def test_bigger_dark_object():
    def paint(img):
        cv2.rectangle(img, (560, 60), (720, 200), (30, 30, 30), -1)     # vật tối ở giữa, xa
        cv2.rectangle(img, (0, 690), (1280, 720), (15, 15, 15), -1)     # cản xe ở mép dưới
    det, _ = check(Cam("front", 120, 45, f=300), paint=paint)
    assert det.n_found == 4


def test_black_border_after_undistort():
    data = rig_data("x")
    world, rig, cam = World(data), Rig(data, "x"), Cam("front", 120, 45, f=300)
    img = cam.render(world)
    valid = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(valid, (640, 360), (640, 420), 0, 0, 360, 255, -1)
    img[valid == 0] = 0
    det, truth = detect_black_squares(img, None, valid), true_points(rig, world, cam)
    for p, t in zip(det.points, truth):
        assert p is None or np.linalg.norm(np.array(p) - t) < MAX_ERROR
    assert det.points[0] is not None and det.points[1] is not None

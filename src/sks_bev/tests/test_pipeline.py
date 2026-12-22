"""Chạy đủ 4 bước với cam ảo rồi so ảnh bev với mặt nền thật."""
import json
import os
import tempfile

import cv2
import numpy as np
from synth import MARGIN, RES, Cam, World, rig_data, true_points

import calibrate_camera as step1
import get_projection_maps as step2
import get_weight_mask as step3
from run import BevPipeline
from surround_view import CameraModel, RigError, load_rig
from surround_view.loader import load_camera_models, save_weights
from surround_view.param_settings import camera_names, corners

GRID = (8, 5)


def render_board(cam, rvec, tvec, cell=8.0):
    """Ảnh bàn cờ (GRID góc trong, ô `cell` cm) ở một tư thế bất kỳ trước cam."""
    w, h = RES
    px, (cols, rows) = 10, GRID
    board = np.full(((rows + 3) * px * 4, (cols + 3) * px * 4), 255, np.uint8)
    s = px * 4
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[(r + 1) * s:(r + 2) * s, (c + 1) * s:(c + 2) * s] = 20
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float64)
    if cam.fisheye:
        rays = cv2.fisheye.undistortPoints(grid, cam.K, cam.D).reshape(-1, 2)
    else:
        rays = (grid.reshape(-1, 2) - cam.K[:2, 2]) / cam.K[[0, 1], [0, 1]]
    R = cv2.Rodrigues(np.float64(rvec))[0]
    H = np.linalg.inv(np.column_stack([R[:, 0], R[:, 1], tvec]))
    q = np.column_stack([rays, np.ones(len(rays))]) @ H.T
    xy = q[:, :2] / q[:, 2:] / cell * s + [board.shape[1] / 2, board.shape[0] / 2] - 0.5
    xy[q[:, 2] <= 0] = -1e6
    maps = xy.reshape(h, w, 2).astype(np.float32)
    img = cv2.remap(board, maps[..., 0], maps[..., 1], cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=170)
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def write_boards(cam, folder, n=18, seed=0, spread=1.0):
    """Đưa bàn cờ qua giữa ảnh, các mép và các góc. spread nhỏ = chỉ quanh quẩn ở giữa."""
    rng = np.random.default_rng(seed)
    places = [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0), (-1.2, 0), (1.2, 0), (0, -1), (0, 1)]
    for i in range(n):
        x, y = places[i % len(places)]
        t = np.array([spread * x * 70 + rng.uniform(-10, 10), spread * y * 35 + rng.uniform(-6, 6), rng.uniform(55, 80)])
        r = np.array([-0.3 * y, 0.5 * x, 0]) + rng.uniform(-0.3, 0.3, 3)
        cv2.imwrite(os.path.join(folder, f"{cam.name}_{i:02d}.png"), render_board(cam, r, t))


def make_rig(folder, **kw):
    data = rig_data(os.path.join(folder, "src"), **kw)
    os.makedirs(data["source"]["path"], exist_ok=True)
    with open(os.path.join(folder, "rig.json"), "w") as f:
        json.dump(data, f)
    return data


def fake_user(world, rig, cams, used):
    """Thay người dùng ở GUI: giữ điểm detect được, điểm thiếu thì đặt vào đúng chỗ."""
    class Gui(object):
        def __init__(self, und, title, labels, points, states, on_change, validate, can_recapture):
            self.name = title.split(" ")[0]
            model = CameraModel(rig, self.name)
            ground = cams[self.name]
            K = model.camera_matrix if model.config.undistort else ground.K
            truth = true_points(rig, world, ground)
            truth = (truth - ground.K[:2, 2]) / np.diag(ground.K)[:2] * np.diag(K)[:2] + K[:2, 2]
            self.points = [tuple(t) if p is None else p for p, t in zip(points, truth)]
            self.states = ["manual" if p is None else s for p, s in zip(points, states)]
            used[self.name] = self.states.count("auto")
            self.problems = validate(self.points)

        def loop(self):
            assert not self.problems, (self.name, self.problems)
            return "ok"
    return Gui


def run_all_steps(folder, fisheye, override=None):
    override = override or {}
    data = make_rig(folder, fisheye=fisheye, override=override)
    world, src = World(data), data["source"]["path"]
    is_fish = {n: override.get(n, {}).get("fisheye", fisheye) for n in camera_names}
    cams = {n: Cam(n, height=130, pitch=50, f=330, fisheye=is_fish[n]) for n in camera_names}

    # bước 1
    for n, cam in cams.items():
        write_boards(cam, src, seed=camera_names.index(n))
    rig = load_rig(folder)
    for n in camera_names:
        assert step1.calibrate_one(rig, n, approve=lambda *a: True)
        if is_fish[n]:
            K = CameraModel(rig, n).camera_matrix
            assert abs(K[0, 0] / 330 - 1) < 0.02 and abs(K[0, 2] - 640) < 12, (n, K)

    # bước 2: chụp ảnh setup, GUI giả
    used, frames, dets = {}, {}, {}
    step2.PointSelector = fake_user(world, rig, cams, used)
    models = {n: CameraModel(rig, n) for n in camera_names}
    for n, cam in cams.items():
        cv2.imwrite(os.path.join(src, f"{n}.png"), cam.render(world))
        stream = step2.open_stream(rig, n)
        frames[n], dets[n] = step2.setup_camera(models[n], stream, np.zeros((rig.layout.total_h, rig.layout.total_w, 3), np.uint8), GRID)
        step2.save_image(rig.snapshot_path(n), frames[n])
        models[n].save()
    drift = step2.corner_report(rig, models, frames, dets, os.path.join(folder, "debug"))
    assert all(v < 3 for v in drift.values()), drift

    # bước 3
    models = load_camera_models(rig)
    result, _ = step3.build(rig, models, step3.read_snapshots(rig), os.path.join(folder, "debug"))
    save_weights(rig, models, result)

    # bước 4
    pipe = BevPipeline(load_rig(folder), luminance=False, white_balance=False)
    bev = pipe(frames)
    return rig, world, models, pipe, bev, used


def compare(rig, world, models, bev):
    """Sai lệch màu trung bình so với nền thật, chỉ tính vùng có cam nhìn thấy."""
    lay = rig.layout
    truth = world.image[MARGIN:-MARGIN, MARGIN:-MARGIN]
    truth = cv2.resize(truth, (lay.total_w, lay.total_h), interpolation=cv2.INTER_LINEAR)
    _, blind = step3.blind_ratio(lay, {n: m.coverage() for n, m in models.items()})
    use = ~(cv2.dilate(blind.astype(np.uint8), np.ones((7, 7))) > 0)
    use[lay.yt:lay.yb, lay.xl:lay.xr] = False
    diff = cv2.absdiff(bev, truth).mean(axis=2)[use]
    return float(diff.mean()), float(use.mean())


def check_rig(fisheye, override=None):
    with tempfile.TemporaryDirectory() as folder:
        rig, world, models, pipe, bev, used = run_all_steps(folder, fisheye, override)
        err, covered = compare(rig, world, models, bev)
        print(f"  lệch màu trung bình so với nền thật {err:.2f}/255, điểm tự detect {used}")
        assert err < 1 and covered > 0.3 and sum(used.values()) >= 8


def test_fisheye_rig():
    check_rig(True)


def test_normal_rig():
    check_rig(False)


def test_mixed_rig():
    check_rig(True, {"back": {"fisheye": False}, "right": {"fisheye": False}})


def expect(folder, *words):
    try:
        BevPipeline(load_rig(folder))
    except RigError as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError(f"không chặn dữ liệu cũ: {words}")


def edit(folder, **change):
    path = os.path.join(folder, "rig.json")
    with open(path) as f:
        data = json.load(f)
    with open(path, "w") as f:
        json.dump({**data, **change}, f)


def test_stale_data_is_blocked():
    """Dựng một bộ cam thường rồi sửa từng thứ một."""
    with tempfile.TemporaryDirectory() as folder:
        data = make_rig(folder)
        rig, world = load_rig(folder), World(data)
        for n in camera_names:
            cam = Cam(n, 130, 50, f=330)
            cv2.imwrite(os.path.join(rig.source["path"], f"{n}.png"), cam.render(world))
        expect(folder, "calibrate_camera")
        for n in camera_names:
            assert step1.calibrate_one(rig, n)
        expect(folder, "get_projection_maps")
        for n in camera_names:
            m = CameraModel(rig, n)
            pts = true_points(rig, world, Cam(n, 130, 50, f=330))
            M, problems = step2.solve(list(pts), rig.layout, n, RES)
            assert not problems, problems
            m.set_projection(M, pts, ["manual"] * 4)
            m.save()
            step2.save_image(rig.snapshot_path(n), cv2.imread(os.path.join(rig.source["path"], f"{n}.png")))
        expect(folder, "get_weight_mask")
        models = load_camera_models(rig)
        frames = step3.read_snapshots(rig)
        result, _ = step3.build(rig, models, frames)
        save_weights(rig, models, result)
        BevPipeline(load_rig(folder))                                   # đủ và khớp -> chạy được

        edit(folder, car_area_cm=[200, 350])                            # sửa số đo
        expect(folder, "get_projection_maps", "get_weight_mask")
        edit(folder, car_area_cm=data["car_area_cm"])
        edit(folder, camera={"fisheye": True, "resolution": list(RES)})  # đổi loại cam
        expect(folder, "calibrate_camera")
        edit(folder, camera={"fisheye": False, "resolution": [640, 360]})
        expect(folder, "calibrate_camera")
        edit(folder, camera=data["camera"])
        BevPipeline(load_rig(folder))

        # vẽ thêm vùng thân xe: weights phải tính lại, vùng đó không còn được dùng
        mask = np.zeros((RES[1], RES[0]), np.uint8)
        mask[560:] = 255
        step2.save_image(rig.exclude_path("left"), mask)
        expect(folder, "left", "get_weight_mask")
        models = load_camera_models(rig)
        assert models["left"].coverage().sum() < 255 * result["FL"]["cover_b"].size * 10
        result, _ = step3.build(rig, models, frames)
        save_weights(rig, models, result)
        BevPipeline(load_rig(folder))

        m = CameraModel(rig, "back")                                    # chọn lại điểm 1 cam
        m.set_projection(m.project_matrix * [[1.01], [1], [1]], m.src_points, ["manual"] * 4)
        m.save()
        expect(folder, "back", "get_weight_mask")


def test_black_squares_do_not_make_holes():
    """Vùng phủ giống nhau dù ô đen đen tuyệt đối."""
    with tempfile.TemporaryDirectory() as folder:
        rig, world, models, pipe, bev, _ = run_all_steps(folder, False)
        G = {c: pipe.birdview.weights[c].copy() for c, _, _ in corners}
        for corner, a, b in corners:
            cover = [rig.layout.corner_view(models[n].coverage(), n, corner) for n in (a, b)]
            both = (cover[0] > 0) & (cover[1] > 0)
            assert (pipe.birdview.masks[corner][both] == 255).all()
            assert np.isfinite(G[corner]).all()


def test_calibration_rejects_bad_input():
    cam = Cam("front", fisheye=True, f=330)
    collector = step1.SampleCollector(GRID, True, RES)
    img = render_board(cam, (0.2, 0.1, 0), (0, 0, 90))
    assert collector.add(img)[1] and not collector.add(img)[1]                             # trùng -> bỏ
    assert not collector.add(render_board(cam, (0.21, 0.1, 0), (0.5, 0, 90)))[1]           # gần như trùng -> bỏ
    assert collector.add(render_board(cam, (-0.5, -0.4, 0), (0, 0, 90)))[1]                 # cùng chỗ, nghiêng khác
    try:
        step1.calibrate(collector.objpoints, collector.imgpoints, RES, True)
    except step1.CalibrationError as e:
        assert "cần ít nhất 10" in str(e)
    else:
        raise AssertionError("phải từ chối khi thiếu góc nhìn")


def test_calibration_drops_outlier():
    cam = Cam("front", fisheye=True, f=330)
    with tempfile.TemporaryDirectory() as folder:
        write_boards(cam, folder)
        collector = step1.SampleCollector(GRID, True, RES)
        for f in sorted(os.listdir(folder)):
            collector.add(cv2.imread(os.path.join(folder, f)))
    assert len(collector) >= 14
    collector.imgpoints[4] = collector.imgpoints[4] + np.random.default_rng(0).normal(0, 12, collector.imgpoints[4].shape)
    rms, K, _, used = step1.calibrate(collector.objpoints, collector.imgpoints, RES, True)
    assert used < len(collector) and rms < 0.5 and abs(K[0, 0] / 330 - 1) < 0.02


def test_fisheye_calibration_many_lenses():
    """Tiêu cự và bộ góc nhìn khác nhau đều phải ra đúng tiêu cự."""
    for seed, f in enumerate((220, 330, 520)):
        cam, rng = Cam("front", fisheye=True, f=f), np.random.default_rng(seed + 10)
        collector = step1.SampleCollector(GRID, True, RES)
        for _ in range(14):
            z = rng.uniform(75, 110) * f / 330
            t = np.array([rng.uniform(-0.45, 0.45) * z * 330 / f, rng.uniform(-0.2, 0.2) * z * 330 / f, z])
            collector.add(render_board(cam, rng.uniform(-0.55, 0.55, 3) * [1, 1, 0.5], t))
        _, K, _, _ = step1.calibrate(collector.objpoints, collector.imgpoints, RES, True)
        assert abs(K[0, 0] / f - 1) < 0.02 and abs(K[0, 2] - 640) < 15, (f, K)


def test_overwrite_needs_confirmation():
    with tempfile.TemporaryDirectory() as folder:
        make_rig(folder)
        rig = load_rig(folder)
        fs = cv2.FileStorage(rig.yaml_path("front"), cv2.FILE_STORAGE_WRITE)
        fs.write("project_matrix", np.eye(3))
        fs.release()
        assert not step1.confirm_overwrite(rig, "front", ask=lambda _: "")
        assert step1.confirm_overwrite(rig, "front", ask=lambda _: "y")
        assert step1.confirm_overwrite(rig, "back", ask=lambda _: "")


def test_warns_when_board_stays_in_center():
    cam, missing = Cam("front", fisheye=True, f=330), {}
    for spread in (0.15, 1.0):
        with tempfile.TemporaryDirectory() as folder:
            write_boards(cam, folder, n=9, spread=spread)
            collector = step1.SampleCollector(GRID, True, RES)
            for f in sorted(os.listdir(folder)):
                collector.add(cv2.imread(os.path.join(folder, f)))
        missing[spread] = collector.missing_sides()
    assert missing[1.0] == [] and len(missing[0.15]) >= 2, missing


def test_corner_report_measures_mismatch():
    """Hai cam khớp nhau thì lệch ~0, đẩy một cam đi 5 cm thì phải đo ra ~5 cm."""
    with tempfile.TemporaryDirectory() as folder:
        data = make_rig(folder, shift=90, square=50, car=(120, 160))
        rig, world = load_rig(folder), World(data)
        models, frames, dets = {}, {}, {}
        for n in camera_names:
            step1.write_yaml(rig, n)
            cam = Cam(n, 200, 60, f=330)
            m, pts = CameraModel(rig, n), true_points(rig, world, cam)
            M, problems = step2.solve(list(pts), rig.layout, n, RES)
            assert not problems, problems
            m.set_projection(M, pts, ["manual"] * 4)
            models[n], frames[n] = m, cam.render(world)
            dets[n] = step2.detect_black_squares(frames[n])
        good = step2.corner_report(rig, models, frames, dets, folder)
        assert len(good) == 4 and max(good.values()) < 1, good
        shift = np.array([[1, 0, 5 * rig.layout.px_per_cm], [0, 1, 0], [0, 0, 1.0]])
        models["front"].project_matrix = shift @ models["front"].project_matrix
        bad = step2.corner_report(rig, models, frames, dets, folder)
        assert abs(bad["FL"] - 5) < 1 and abs(bad["FR"] - 5) < 1 and bad["BL"] < 1, bad


def test_bev_preview_shows_targets():
    """4 điểm đích vẽ đúng góc car area cho cả 4 cam, đổi màu theo trạng thái."""
    for square in (None, 60):
        with tempfile.TemporaryDirectory() as folder:
            make_rig(folder, square=square)
            lay = load_rig(folder).layout
        blank = np.zeros((lay.total_h, lay.total_w, 3), np.uint8)
        for n in camera_names:
            out = step2.draw_targets(blank, lay, n, [(1, 1), (1, 1), None, None], active=2)
            scale = (out.shape[1] - 90) / lay.total_w
            for i, (x, y) in enumerate(lay.to_bev(n, lay.project_keypoints[n]) * scale + 45):
                around = out[int(y) - 9:int(y) + 10, int(x) - 9:int(x) + 10].reshape(-1, 3)
                color = {0: (0, 220, 0), 1: (0, 220, 0), 2: (0, 255, 255), 3: (0, 0, 255)}[i]
                assert (around == color).all(axis=1).sum() > 40, (n, i)

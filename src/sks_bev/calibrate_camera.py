"""
Bước 1: calibrate -> yaml/<bộ>/<cam>.yaml

Chưa có yaml/<bộ>/rig.json thì lệnh này tạo file mẫu để điền.
- Cam bật undistort (mặc định: fisheye): đưa bàn cờ qua nhiều vị trí/độ nghiêng trước cam đã gắn trên xe.
- Cam tắt undistort: không cần bàn cờ, chỉ kiểm tra nguồn ảnh và ghi resolution.

Ví dụ:
    python src/sks_bev/calibrate_camera.py -y yaml/xe1
    python src/sks_bev/calibrate_camera.py -y yaml/xe1 -camera front
    python src/sks_bev/calibrate_camera.py -y yaml/xe1 -v assets/videos/calib_xe1
"""
import argparse
import os

import cv2
import numpy as np

from find_corners.chessboard import chess_board_corners
from surround_view import CameraModel, RigError, display_image, load_rig
from surround_view.param_settings import camera_names
from surround_view.sources import add_source_args, apply_source_args, open_stream

MAX_RMS = 3.0            # px, lớn hơn coi như calibrate hỏng
HARD_MIN_SAMPLES = 3
# OpenCV 5 chuyển các cờ cv2.fisheye.CALIB_* sang cv2.CALIB_* và đổi giá trị
FISHEYE_FLAGS = cv2.fisheye if hasattr(cv2.fisheye, "CALIB_FIX_SKEW") else cv2
FISHEYE_FOCAL_GUESSES = (0.3, 0.2, 0.45, 0.12, 0.7)     # so với chiều rộng ảnh
NEW_POSITION = 0.04      # góc nhìn mới: các góc bàn cờ dịch trung bình >= 4% đường chéo ảnh...
EDGE = 0.25              # bàn cờ phải tới được dải 25% sát mỗi mép ảnh
NEW_TILT = 0.03          # ...hoặc bàn cờ đổi hình dạng (nghiêng, xa/gần) >= 3% kích thước của nó


class CalibrationError(RigError):
    pass


# ---------------- tính toán ----------------
def check_result(rms, K, resolution):
    """Lý do loại kết quả: tiêu cự vô lý, tâm nằm ngoài ảnh, sai số lớn."""
    w, h = resolution
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    problems = []
    if not (0 < fx < 10 * w and 0 < fy < 10 * w):
        problems.append(f"tiêu cự vô lý (fx={fx:.0f}, fy={fy:.0f})")
    if not (0 < cx < w and 0 < cy < h):
        problems.append(f"tâm ảnh nằm ngoài ảnh (cx={cx:.0f}, cy={cy:.0f})")
    if not rms <= MAX_RMS:
        problems.append(f"RMS quá lớn ({rms:.2f} px > {MAX_RMS})")
    return problems


def solve_fisheye(objpoints, imgpoints, resolution, guess=None):
    """
    cv2.fisheye.calibrate rất nhạy với tiêu cự ban đầu: giá trị mặc định của OpenCV có thể
    phân kỳ ngay cả với dữ liệu tốt. Thử nhiều tiêu cự rồi lấy kết quả có RMS nhỏ nhất.
    """
    w, h = resolution
    flags = (FISHEYE_FLAGS.CALIB_RECOMPUTE_EXTRINSIC + FISHEYE_FLAGS.CALIB_FIX_SKEW
             + FISHEYE_FLAGS.CALIB_USE_INTRINSIC_GUESS)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    starts = [np.array([[f * w, 0, w / 2], [0, f * w, h / 2], [0, 0, 1]]) for f in FISHEYE_FOCAL_GUESSES]
    if guess is not None:
        starts.insert(0, guess)
    best, last_error = None, None
    for K0 in starts:
        try:
            out = cv2.fisheye.calibrate(objpoints, imgpoints, resolution, K0.copy(), np.zeros((4, 1)),
                                        None, None, flags, criteria)
        except cv2.error as e:
            last_error = e
            continue
        if np.isfinite(out[0]) and np.isfinite(out[1]).all() and (best is None or out[0] < best[0]):
            best = out
        if best is not None and best[0] < 1.0:
            break
    if best is None:
        raise CalibrationError(f"OpenCV không giải được với mọi tiêu cự ban đầu: {last_error}")
    return best


def solve(objpoints, imgpoints, resolution, fisheye, guess=None):
    """Một lần calibrate. Trả về (rms, K, D, sai số từng mẫu)."""
    if fisheye:
        rms, K, D, rvecs, tvecs = solve_fisheye(objpoints, imgpoints, resolution, guess)
    else:
        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, resolution, None, None)
    errors = []
    for obj, img, r, t in zip(objpoints, imgpoints, rvecs, tvecs):
        if fisheye:
            proj, _ = cv2.fisheye.projectPoints(obj, r, t, K, D)
        else:
            proj, _ = cv2.projectPoints(obj, r, t, K, D)
        d = proj.reshape(-1, 2) - img.reshape(-1, 2)
        errors.append(float(np.sqrt((d ** 2).sum(axis=1).mean())))
    return rms, K, D, np.array(errors)


def calibrate(objpoints, imgpoints, resolution, fisheye, min_samples=10):
    """
    Calibrate, bỏ các mẫu có sai số vượt trội rồi calibrate lại một lần.
    Trả về (rms, K, D, số mẫu dùng) hoặc raise CalibrationError.
    """
    min_samples = max(min_samples, HARD_MIN_SAMPLES)
    obj, img = list(objpoints), list(imgpoints)
    if len(obj) < min_samples:
        raise CalibrationError(f"chỉ có {len(obj)} góc nhìn bàn cờ khác nhau, cần ít nhất {min_samples}")
    try:
        rms, K, D, errors = solve(obj, img, resolution, fisheye)
        keep = errors <= max(2.5 * np.median(errors), 0.5)
        if not keep.all() and keep.sum() >= min_samples:
            print(f"  Bỏ {(~keep).sum()} mẫu có sai số lớn, calibrate lại")
            obj, img = [o for o, k in zip(obj, keep) if k], [i for i, k in zip(img, keep) if k]
            rms, K, D, errors = solve(obj, img, resolution, fisheye, K)
    except cv2.error as e:
        raise CalibrationError(f"OpenCV không giải được: {e}")

    print(f"  RMS reprojection error: {rms:.4f} px ({len(obj)} mẫu)")
    problems = check_result(rms, K, resolution)
    if problems:
        raise CalibrationError("; ".join(problems))
    return rms, K, D, len(obj)


# ---------------- lấy mẫu ----------------
class SampleCollector(object):
    """Gom các góc nhìn bàn cờ khác nhau, bỏ những khung hình gần giống mẫu đã có."""

    def __init__(self, grid, fisheye, resolution):
        self.grid, self.fisheye = grid, fisheye
        self.min_move = NEW_POSITION * np.hypot(*resolution)
        self.objpoints, self.imgpoints, self.views = [], [], []
        self.covered = np.zeros((resolution[1], resolution[0]), np.uint8)
        self.last_frame = None      # khung hình của mẫu mới nhất, để xem trước undistort

    def __len__(self):
        return len(self.views)

    def is_new(self, pts):
        def differs(a, b):
            if np.linalg.norm(a - b, axis=1).mean() >= self.min_move:
                return True
            size = np.linalg.norm(np.ptp(a, axis=0))
            return np.linalg.norm((a - a.mean(axis=0)) - (b - b.mean(axis=0)), axis=1).mean() >= NEW_TILT * size

        # bàn cờ có thể được đọc theo thứ tự ngược, so cả hai chiều
        return all(differs(v, pts) and differs(v, pts[::-1]) for v in self.views)

    def missing_sides(self):
        """
        Các phía ảnh mà bàn cờ chưa tới. RMS vẫn nhỏ khi thiếu, nhưng vùng đó khử méo sai
        vì hệ số méo bị ngoại suy.
        """
        if not self.views:
            return ["trái", "phải", "trên", "dưới"]
        h, w = self.covered.shape
        pts = np.concatenate(self.views)
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        checks = (("trái", x0 < EDGE * w), ("phải", x1 > (1 - EDGE) * w),
                  ("trên", y0 < EDGE * h), ("dưới", y1 > (1 - EDGE) * h))
        return [side for side, ok in checks if not ok]

    def add(self, frame):
        """Trả về (corners hoặc None, có phải góc nhìn mới)."""
        found, obj, img, corners = chess_board_corners(frame, self.grid, self.fisheye)
        if not found:
            return None, False
        pts = corners.reshape(-1, 2)
        if not self.is_new(pts):
            return corners, False
        self.objpoints.append(obj)
        self.imgpoints.append(img)
        self.views.append(pts.copy())
        self.last_frame = frame.copy()
        cv2.fillConvexPoly(self.covered, cv2.convexHull(pts.astype(np.int32)), 255)
        return corners, True

    def draw(self, frame, corners, name, target, live):
        vis = frame.copy()
        green = vis.copy()
        green[self.covered > 0] = (0, 200, 0)
        cv2.addWeighted(green, 0.25, vis, 0.75, 0, vis)
        if corners is not None:
            cv2.drawChessboardCorners(vis, self.grid, corners, True)
        lines = [f"{name} | goc nhin: {len(self)}/{target} | phu {100 * (self.covered > 0).mean():.0f}% anh",
                 "dua ban co toi vung chua xanh, nghieng nhieu huong"]
        if live:
            lines.append("c: calibrate | q: huy")
        for i, text in enumerate(lines):
            cv2.putText(vis, text, (20, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, text, (20, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return vis


def collect(stream, collector, target, min_samples, step=1, live=False, show=False):
    """
    Live: chạy tới khi nhấn c hoặc đủ target. Ảnh/video: đọc hết.
    Trả về False nếu người dùng huỷ (q).
    """
    window = f"calibrate {stream.name}"
    i = -1
    try:
        while True:
            frame = stream.read()
            if frame is None:
                if not live:
                    return True
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    return False
                continue
            i += 1
            corners, new = collector.add(frame) if i % step == 0 else (None, False)
            if new:
                print(f"  góc nhìn {len(collector)}/{target}")
            if show or live:
                cv2.imshow(window, collector.draw(frame, corners, stream.name, target, live))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return False
                if live and key == ord("c"):
                    if len(collector) >= min_samples:
                        return True
                    print(f"  Mới có {len(collector)} góc nhìn, cần ít nhất {min_samples}")
            if live and len(collector) >= target:
                return True
    finally:
        if show or live:
            cv2.destroyAllWindows()


# ---------------- lưu ----------------
def write_yaml(rig, name, K=None, D=None):
    """Ghi yaml mới. project_matrix cũ (nếu có) không còn đúng nên không giữ lại."""
    path = rig.yaml_path(name)
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise OSError(f"Không ghi được {path}")
    cam = rig.cameras[name]
    fs.write("resolution", np.int32(cam.resolution))
    fs.write("fisheye", int(cam.fisheye))
    if K is not None:
        fs.write("camera_matrix", K)
        fs.write("dist_coeffs", D)
    fs.release()
    print(f"[{name}] đã lưu {path}")


def is_ready(rig, name):
    """Đã có yaml khớp với rig.json chưa."""
    try:
        CameraModel(rig, name)
        return True
    except RigError:
        return False


def confirm_overwrite(rig, name, ask=input):
    path = rig.yaml_path(name)
    if not os.path.isfile(path):
        return True
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    has_projection = not fs.getNode("project_matrix").empty()
    fs.release()
    if not has_projection:
        return True
    print(f"[{name}] {path} đã có project_matrix. Calibrate lại sẽ xoá nó, "
          "phải làm lại get_projection_maps.py và get_weight_mask.py.")
    return ask("Tiếp tục? [y/N] ").strip().lower() == "y"


def preview(rig, name, frame, K, D):
    """Hiện ảnh trước/sau undistort. Enter: lưu, q: bỏ."""
    init = cv2.fisheye.initUndistortRectifyMap if rig.cameras[name].fisheye else cv2.initUndistortRectifyMap
    maps = init(K, D, np.eye(3), K, rig.cameras[name].resolution, cv2.CV_16SC2)
    after = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
    ok = display_image(f"{name}: truoc | sau undistort - Enter: luu, q: bo", np.hstack([frame, after]))
    cv2.destroyAllWindows()
    return ok


def calibrate_one(rig, name, target=20, min_samples=10, step=1, show=False, approve=preview, ask=input):
    """Trả về True nếu cam đã sẵn sàng cho bước 2."""
    cam = rig.cameras[name]
    print(f"[{name}] {'fisheye' if cam.fisheye else 'cam thường'}, undistort {'bật' if cam.undistort else 'tắt'}")
    if not cam.undistort and is_ready(rig, name):
        print(f"[{name}] đã sẵn sàng, không cần làm lại")
        return True
    if not confirm_overwrite(rig, name, ask):
        print(f"[{name}] giữ nguyên file cũ")
        return is_ready(rig, name)

    stream = open_stream(rig, name)
    try:
        stream.wait_ready()
        if not cam.undistort:
            write_yaml(rig, name)
            return True
        stream.rewind()
        collector = SampleCollector(rig.chess_grid, cam.fisheye, cam.resolution)
        if not collect(stream, collector, target, min_samples, step, rig.source["type"] == "live", show):
            print(f"[{name}] đã huỷ")
            return False
        _, K, D, _ = calibrate(collector.objpoints, collector.imgpoints, cam.resolution, cam.fisheye, min_samples)
        missing = collector.missing_sides()
        if missing:
            print(f"[{name}] CẢNH BÁO: bàn cờ chưa tới phía {', '.join(missing)} của ảnh, "
                  "rìa ảnh có thể khử méo sai dù RMS nhỏ. Nên lấy mẫu lại.")
        if not approve(rig, name, collector.last_frame, K, D):
            print(f"[{name}] không lưu")
            return False
        write_yaml(rig, name, K, D)
        return True
    finally:
        stream.close()


def main():
    parser = argparse.ArgumentParser(description="Bước 1: calibrate camera")
    parser.add_argument("-y", "--yaml", required=True, help="folder của bộ cam, chứa rig.json")
    parser.add_argument("-camera", "--camera", nargs="+", choices=camera_names, default=camera_names)
    add_source_args(parser)
    parser.add_argument("-min", "--min_samples", type=int, default=10, help="số góc nhìn tối thiểu")
    parser.add_argument("-target", "--target", type=int, default=20, help="live: đủ số này thì tự calibrate")
    parser.add_argument("-framestep", type=int, default=5, help="video/live: tìm bàn cờ mỗi n frame")
    parser.add_argument("-debug", "--debug", action="store_true", help="hiện khung hình khi đọc ảnh/video")
    args = parser.parse_args()

    rig = apply_source_args(load_rig(args.yaml, create=True), args)
    step = 1 if rig.source["type"] == "images" else max(1, args.framestep)
    failed = []
    for name in args.camera:
        try:
            if not calibrate_one(rig, name, args.target, args.min_samples, step, args.debug):
                failed.append(name)
        except RigError as e:
            print(f"[{name}] thất bại: {e}")
            failed.append(name)
    if failed:
        raise SystemExit(f"Chưa xong: {', '.join(failed)}. Chạy lại với -camera {' '.join(failed)}")
    print(f"Xong. Bước tiếp: python src/sks_bev/get_projection_maps.py -y {args.yaml}")


if __name__ == "__main__":
    try:
        main()
    except RigError as e:
        raise SystemExit(f"Lỗi: {e}")

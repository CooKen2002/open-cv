"""
Bước 2: lấy 4 điểm trên ảnh (đã undistort nếu bật) để tính ma trận chiếu cho từng cam.

Tool tự detect góc ô đen, luôn mở GUI để kiểm tra, kéo chỉnh hoặc đặt thêm điểm còn thiếu.
Thứ tự điểm (theo hướng nhìn của cam, "trên" = xa xe):
    0: góc trên-phải ô đen trái      1: góc trên-trái ô đen phải
    2: góc dưới-phải ô đen trái      3: góc dưới-trái ô đen phải

Ví dụ:
    python src/demo_sks_bev/get_projection_maps.py -y yaml/xe1
    python src/demo_sks_bev/get_projection_maps.py -y yaml/xe1 -camera front --redetect --debug
"""
import argparse
import os

import cv2
import numpy as np

from find_corners.black_squares import detect_black_squares
from surround_view import CameraModel, PointSelector, RigError, display_image, flip, load_rig, project
from surround_view.param_settings import camera_names, corners
from surround_view.projection import POINT_LABELS, solve
from surround_view.simple_gui import fit_to_screen
from surround_view.sources import add_source_args, apply_source_args, open_stream
from surround_view.utils import save_image

PREVIEW = "BEV preview"
# ô đen ở mỗi góc bev nằm bên nào trong ảnh của từng cam
SQUARE_SIDE = {("front", "FL"): "left", ("front", "FR"): "right", ("back", "BR"): "left", ("back", "BL"): "right",
               ("left", "BL"): "left", ("left", "FL"): "right", ("right", "FR"): "left", ("right", "BR"): "right"}


def paste(canvas, layout, proj, name):
    """Dán ảnh đã chiếu + flip vào khung bev (chỉ pixel khác đen)."""
    h, w = proj.shape[:2]
    y = layout.total_h - h if name == "back" else 0
    x = layout.total_w - w if name == "right" else 0
    region = canvas[y:y + h, x:x + w]
    mask = proj.any(axis=2)
    region[mask] = proj[mask]
    return canvas


def draw_layout(canvas, layout):
    out = canvas.copy()
    cv2.rectangle(out, (layout.xl, layout.yt), (layout.xr, layout.yb), (0, 255, 0), 3)
    return out


def draw_targets(canvas, layout, name, points, active=None, margin=45):
    """
    Màn bev để đối chiếu khi chọn điểm: vị trí đích 0..3 của cam đang làm và viền hai ô đen.
    Xanh = đã đặt điểm, đỏ = còn thiếu, vàng = điểm sẽ đặt ở lần click kế tiếp.
    """
    small = fit_to_screen(draw_layout(canvas, layout), 720 - 2 * margin, 900 - 2 * margin)
    scale = small.shape[1] / layout.total_w
    out = cv2.copyMakeBorder(small, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(70, 70, 70))

    def to_screen(pts):
        return np.int32(np.round(layout.to_bev(name, pts) * scale)) + margin

    target = layout.project_keypoints[name]
    (x0, far), (x1, _), (_, near), _ = target
    width = layout.project_shapes[name][0]
    left, right = (layout.square or x0), (layout.square or width - x1)
    for a, b in ((x0 - left, x0), (x1, x1 + right)):
        cv2.polylines(out, [to_screen([(a, far), (b, far), (b, near), (a, near)])], True, (255, 255, 0), 1)

    screen = to_screen(target)
    center = screen.mean(axis=0)
    for i, p in enumerate(screen):
        color = (0, 255, 255) if i == active else (0, 0, 255) if points[i] is None else (0, 220, 0)
        cv2.circle(out, tuple(int(v) for v in p), 8, color, -1 if points[i] is not None else 2)
        # số nằm phía trong vùng 4 điểm để không đè lên ô đen
        d = center - p
        x, y = p + 24 * d / max(np.linalg.norm(d), 1e-6) + (-7, 8)
        for c, t in (((0, 0, 0), 5), (color, 2)):
            cv2.putText(out, str(i), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, t)
    cv2.putText(out, f"{name}: xanh = da dat, do = thieu, vang = dang chon", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def initial_points(model, detection, redetect=False):
    """Ưu tiên điểm đã lưu của lần trước, chưa có thì lấy điểm detect."""
    if model.src_points is not None and not redetect:
        old = (model.point_state or "").split(",")
        states = ["estimated" if s == "estimated" else "saved" for s in old]
        return [tuple(p) for p in model.src_points], states if len(states) == 4 else ["saved"] * 4
    return list(detection.points), ["auto"] * 4


def setup_camera(model, stream, base, chess_grid, redetect=False, live=False, on_detect=None):
    """GUI của một cam. Trả về (ảnh gốc, detection) sau khi đặt projection vào model, None nếu bỏ qua."""
    name, layout, size = model.camera_name, model.layout, model.config.resolution
    valid = model.valid_mask()
    while True:
        stream.rewind()
        frame = stream.wait_ready()
        und = model.undistort(frame)
        det = detect_black_squares(und, chess_grid, valid)
        print(f"[{name}] detect: {det.message}")
        if on_detect:
            on_detect(name, det)

        def on_change(points):
            canvas = base.copy()
            M, _ = solve(points, layout, name, size)
            if M is not None:
                paste(canvas, layout, flip(project(und, M, model.project_shape), name), name)
            cv2.imshow(PREVIEW, draw_targets(canvas, layout, name, points, gui.next_slot()))

        points, states = initial_points(model, det, redetect)
        gui = PointSelector(und, f"{name} - 4 diem", POINT_LABELS, points, states, on_change,
                            lambda pts: solve(pts, layout, name, size)[1], can_recapture=live)
        result = gui.loop()
        if result == "recapture":
            redetect = True     # góc cam vừa đổi, điểm cũ không còn đúng
            continue
        if result == "cancel":
            return None
        M, _ = solve(gui.points, layout, name, size)
        model.set_projection(M, gui.points, gui.states)
        return frame, det


def square_center(quad, matrix):
    """Tâm ô đen trên ảnh chiếu: giao điểm hai đường chéo không đổi qua phép chiếu."""
    q = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    t = np.linalg.solve(np.column_stack([q[2] - q[0], q[1] - q[3]]), q[1] - q[0])[0]
    return q[0] + t * (q[2] - q[0])


def corner_report(rig, models, frames, detections, out_dir):
    """Debug: ở mỗi góc, lưu ảnh cam A | cam B | chênh lệch và đo độ lệch tâm ô đen (cm)."""
    layout = rig.layout
    ready = {n: m for n, m in models.items() if m.project_matrix is not None and n in frames}
    proj = {n: m.process(frames[n]) for n, m in ready.items()}
    cover = {n: m.coverage() for n, m in ready.items()}
    report = {}
    for corner, a, b in corners:
        if a not in ready or b not in ready:
            continue
        im_a, im_b, ca, cb = (layout.corner_view(d[n], n, corner)
                              for d, n in ((proj, a), (proj, b), (cover, a), (cover, b)))
        diff = cv2.absdiff(im_a, im_b)
        diff[(ca == 0) | (cb == 0)] = 0
        save_image(os.path.join(out_dir, f"corner_{corner}.png"), np.hstack([im_a, im_b, diff]))

        quads = {n: detections[n].squares[SQUARE_SIDE[n, corner]] for n in (a, b)}
        if any(q is None for q in quads.values()):
            print(f"[góc {corner}] không đo được độ lệch (cần cả hai cam thấy trọn ô đen)")
            continue
        pa, pb = (layout.to_bev(n, square_center(q, ready[n].project_matrix))[0] for n, q in quads.items())
        report[corner] = float(np.linalg.norm(pa - pb) / layout.px_per_cm)
        print(f"[góc {corner}] tâm ô đen giữa cam {a} và {b} lệch {report[corner]:.1f} cm")
    return report


def main():
    parser = argparse.ArgumentParser(description="Bước 2: tính project_matrix cho từng cam")
    parser.add_argument("-y", "--yaml", required=True, help="folder của bộ cam, chứa rig.json")
    parser.add_argument("-camera", "--camera", nargs="+", choices=camera_names, default=camera_names)
    add_source_args(parser)
    parser.add_argument("--redetect", action="store_true", help="bỏ điểm đã lưu, detect lại từ đầu")
    parser.add_argument("-scale", nargs=2, type=float, help="scale x y của ảnh undistort (nhỏ hơn 1 = nhìn rộng hơn)")
    parser.add_argument("-shift", nargs=2, type=float, help="shift x y của ảnh undistort (px)")
    parser.add_argument("-o", "--output", help="folder ảnh debug (mặc định results/<bộ>)")
    parser.add_argument("--debug", action="store_true", help="lưu ảnh detect, ảnh chiếu và so khớp từng góc")
    args = parser.parse_args()

    rig = apply_source_args(load_rig(args.yaml), args)
    out_dir = args.output or rig.output_dir
    models = {name: CameraModel(rig, name) for name in camera_names}

    redetect = {name: args.redetect for name in args.camera}
    if args.scale or args.shift:
        for name in args.camera:
            if not models[name].config.undistort:
                print(f"[{name}] undistort đang tắt nên -scale/-shift không có tác dụng")
                continue
            models[name].set_scale_and_shift(args.scale, args.shift)
            redetect[name] = True       # ảnh đã đổi, điểm cũ không còn đúng

    canvas = np.zeros((rig.layout.total_h, rig.layout.total_w, 3), np.uint8)
    frames, detections, skipped = {}, {}, []
    for name, model in models.items():      # nền preview: các cam đã xong từ trước
        path = rig.snapshot_path(name)
        if name in args.camera or model.layout_hash != rig.layout.hash or not os.path.isfile(path):
            continue
        frames[name] = cv2.imread(path)
        if args.debug:
            detections[name] = detect_black_squares(model.undistort(frames[name]), rig.chess_grid,
                                                    model.valid_mask())
        paste(canvas, rig.layout, model.process(frames[name]), name)

    def save_detect(name, det):
        if args.debug:
            save_image(os.path.join(out_dir, f"{name}_detect.png"), det.debug)

    for name in args.camera:
        model = models[name]
        stream = open_stream(rig, name)
        try:
            result = setup_camera(model, stream, canvas, rig.chess_grid, redetect[name],
                                  rig.source["type"] == "live", save_detect)
        finally:
            stream.close()
        if result is None:
            print(f"[{name}] bỏ qua, không lưu")
            skipped.append(name)
            continue
        frames[name], detections[name] = result
        # ảnh này được dùng lại ở bước 3 để mọi bước cùng một góc nhìn
        save_image(rig.snapshot_path(name), frames[name])
        model.save()
        print(f"[{name}] đã lưu project_matrix vào {model.camera_file}")
        if "estimated" in model.point_state:
            print(f"[{name}] CẢNH BÁO: có điểm đặt ngoài khung hình (ước lượng), ảnh bev của cam này có thể lệch")
        proj = model.process(frames[name])
        paste(canvas, rig.layout, proj, name)
        if args.debug:
            save_image(os.path.join(out_dir, f"{name}_proj.png"), proj)

    cv2.destroyAllWindows()
    if args.debug:
        corner_report(rig, {n: m for n, m in models.items() if n not in skipped}, frames, detections, out_dir)
        save_image(os.path.join(out_dir, "bev_preview.png"), draw_layout(canvas, rig.layout))
        print(f"Ảnh debug: {out_dir}")
    if skipped:
        raise SystemExit(f"Chưa xong: {', '.join(skipped)}. Chạy lại với -camera {' '.join(skipped)}")
    display_image("BEV (chua tron) - Enter/q de dong", draw_layout(canvas, rig.layout), max_w=720, max_h=900)
    cv2.destroyAllWindows()
    print(f"Xong. Bước tiếp: python src/demo_sks_bev/get_weight_mask.py -y {args.yaml}")


if __name__ == "__main__":
    try:
        main()
    except RigError as e:
        raise SystemExit(f"Lỗi: {e}")

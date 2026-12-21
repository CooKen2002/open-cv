"""
Bước 3: tính trọng số trộn và mask cho 4 góc giao thoa -> yaml/<bộ>/weights.npz

Vùng phủ của mỗi cam tính từ hình học nên không phụ thuộc màu nền hay ô đen.
Dùng ảnh trong yaml/<bộ>/snapshots (chụp ở bước 2) để xem trước kết quả.

Ví dụ:
    python src/demo_sks_bev/get_weight_mask.py -y yaml/xe1 --debug
    python src/demo_sks_bev/get_weight_mask.py -y yaml/xe1 --exclude left right    # vẽ vùng thân xe cần loại
"""
import argparse
import os

import cv2
import numpy as np

from surround_view import BirdView, PolygonSelector, RigError, display_image, load_rig
from surround_view.birdview import compute_weights
from surround_view.loader import load_camera_models, project_all, save_weights
from surround_view.param_settings import camera_names, corners
from surround_view.utils import save_image


def read_snapshots(rig):
    frames = {}
    for name in camera_names:
        path = rig.snapshot_path(name)
        frames[name] = cv2.imread(path) if os.path.isfile(path) else None
        if frames[name] is None:
            raise RigError(f"Thiếu {path}, hãy chạy get_projection_maps.py -camera {name}")
    return frames


def draw_exclude(rig, models, frames, names):
    for name in names:
        mask = PolygonSelector(models[name].undistort(frames[name]), f"{name} - ve vung than xe can loai").loop()
        path = rig.exclude_path(name)
        if mask is None:
            print(f"[{name}] giữ nguyên vùng loại")
        elif mask.any():
            save_image(path, mask)
            print(f"[{name}] đã lưu {path}")
        elif os.path.isfile(path):
            os.remove(path)
            print(f"[{name}] đã bỏ vùng loại")


def blind_ratio(layout, coverages):
    """Tỉ lệ diện tích quanh xe mà không cam nào thấy, và mask của vùng đó."""
    seen = np.zeros((layout.total_h, layout.total_w), np.uint8)
    for side, name in zip("FBLR", ("front", "back", "left", "right")):
        layout.region(seen, side)[:] = layout.middle_view(coverages[name], name)
    for corner, a, b in corners:
        layout.region(seen, corner)[:] = (layout.corner_view(coverages[a], a, corner)
                                          | layout.corner_view(coverages[b], b, corner))
    car = layout.region(seen, "C")
    car[:] = 255
    return float((seen == 0).sum() / (seen.size - car.size)), seen == 0


def debug_corner(layout, corner, a, b, item, projected):
    """4 ô: vùng phủ + hai đa giác | vùng chồng lấn | heatmap G (đỏ = cam A) | kết quả trộn."""
    im_a, im_b = (layout.corner_view(projected[n], n, corner) for n in (a, b))
    G = item["G"]
    cover = np.zeros((*G.shape, 3), np.uint8)
    cover[item["cover_a"] > 0] += np.uint8([0, 0, 150])
    cover[item["cover_b"] > 0] += np.uint8([150, 0, 0])
    for poly, color in ((item["poly_a"], (0, 255, 255)), (item["poly_b"], (255, 255, 0))):
        if poly is not None:
            cv2.polylines(cover, [poly], True, color, 2)
    heat = cv2.applyColorMap((G * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat[(item["cover_a"] == 0) & (item["cover_b"] == 0)] = 0
    blend = (im_a * G[..., None] + im_b * (1 - G[..., None])).astype(np.uint8)
    tiles = [cover, cv2.cvtColor(item["overlap"], cv2.COLOR_GRAY2BGR), heat, blend]
    for tile, text in zip(tiles, (f"{corner}: do={a} xanh={b}", "chong lan", f"trong so {a}", "ket qua")):
        cv2.putText(tile, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return np.hstack(tiles)


def build(rig, models, frames, debug_dir=None):
    """Tính weights + ảnh bev thử. Trả về (kết quả từng góc, ảnh bev)."""
    layout = rig.layout
    coverages = {name: model.coverage() for name, model in models.items()}
    result = compute_weights(layout, coverages)
    for corner, a, b in corners:
        item = result[corner]
        print(f"[góc {corner}] {a} + {b}: chồng lấn {(item['overlap'] > 0).mean():.0%}")
        if item["poly_a"] is None or item["poly_b"] is None:
            print(f"[góc {corner}] CẢNH BÁO: không có vùng chuyển tiếp giữa {a} và {b}, "
                  f"dùng hẳn cam {a} nên có thể thấy đường nối")
    ratio, blind = blind_ratio(layout, coverages)
    print(f"Vùng không cam nào thấy: {ratio:.1%}")

    projected = project_all(models, frames)
    view = BirdView(layout, {c: r["G"] for c, r in result.items()}, {c: r["overlap"] for c, r in result.items()})
    image = view.process(projected)
    if debug_dir:
        for corner, a, b in corners:
            save_image(os.path.join(debug_dir, f"weights_{corner}.png"),
                       debug_corner(layout, corner, a, b, result[corner], projected))
        marked = image.copy()
        marked[blind] = (255, 0, 255)
        save_image(os.path.join(debug_dir, "blind.png"), marked)
        print(f"Ảnh debug: {debug_dir}")
    return result, image


def main():
    parser = argparse.ArgumentParser(description="Bước 3: tính weights và mask")
    parser.add_argument("-y", "--yaml", required=True, help="folder của bộ cam, chứa rig.json")
    parser.add_argument("--exclude", nargs="+", choices=camera_names, default=[],
                        help="vẽ vùng thân xe cần loại cho các cam này")
    parser.add_argument("-o", "--output", help="folder ảnh kết quả (mặc định results/<bộ>)")
    parser.add_argument("--debug", action="store_true", help="lưu ảnh debug từng góc")
    args = parser.parse_args()

    rig = load_rig(args.yaml)
    out_dir = args.output or rig.output_dir
    models = load_camera_models(rig)
    frames = read_snapshots(rig)
    draw_exclude(rig, models, frames, args.exclude)

    print("Đang tính weights/masks (có thể mất một lúc) ...")
    result, image = build(rig, models, frames, out_dir if args.debug else None)
    ok = display_image("BirdView - Enter: luu, q: huy", image, max_w=720, max_h=900)
    cv2.destroyAllWindows()
    if not ok:
        raise SystemExit("Không lưu.")
    print(f"Đã lưu {save_weights(rig, models, result)}")
    save_image(os.path.join(out_dir, "bev.png"), image)
    print(f"Xong. Bước tiếp: python src/demo_sks_bev/run.py -y {args.yaml}")


if __name__ == "__main__":
    try:
        main()
    except RigError as e:
        raise SystemExit(f"Lỗi: {e}")

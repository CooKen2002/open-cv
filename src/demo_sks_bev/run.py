"""
Chạy bev từ 4 camera (cần đã có yaml + project_matrix + weights/masks).

Ví dụ:
    python src/demo_sks_bev/run.py -y yaml/demo1 -i assets/images/demo1
    python src/demo_sks_bev/run.py -y yaml/demo1 -v assets/videos/demo1 -s results/bev.mp4
    python src/demo_sks_bev/run.py -y yaml/demo1 -l 0 1 2 3      # thứ tự: front back left right
"""
import argparse
import os
import time
from pathlib import Path

import cv2

import surround_view.param_settings as settings
from surround_view import display_image
from surround_view.loader import load_birdview, load_camera_models, project_all
from surround_view.simple_gui import fit_to_screen

VIDEO_EXTENSIONS = ("mp4", "avi", "mov", "mkv")
WINDOW = "BEV"


class BevPipeline(object):
    def __init__(self, yaml_folder, luminance=True, white_balance=True):
        self.models = load_camera_models(yaml_folder)
        self.birdview = load_birdview(yaml_folder)
        self.luminance = luminance
        self.white_balance = white_balance

    def __call__(self, frames):
        projected = project_all(self.models, frames)
        return self.birdview.process(projected, self.luminance, self.white_balance).copy()


def images_demo(pipeline, images_path, extension, save_path):
    folder = Path(images_path)
    frames = {}
    for name in settings.camera_names:
        img = cv2.imread(str(folder / f"{name}.{extension}"))
        if img is None:
            raise FileNotFoundError(f"Không đọc được ảnh {name}.{extension} trong {folder}")
        frames[name] = img

    t = time.perf_counter()
    bev = pipeline(frames)
    print(f"Thời gian xử lý: {(time.perf_counter() - t) * 1000:.1f} ms")
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        cv2.imwrite(save_path, bev)
        print(f"Đã lưu {save_path}")
    display_image(WINDOW, bev, max_w=720, max_h=900)
    cv2.destroyAllWindows()


def capture_loop(pipeline, caps, save_path, loop_video, fps):
    """Đọc đồng thời 4 nguồn, ghép bev và hiển thị. q/Esc để thoát."""
    writer = None
    n_frames = 0
    delay = max(1, int(1000 / fps)) if loop_video else 1
    try:
        while True:
            frames = {}
            for name, cap in caps.items():
                ok, frame = cap.read()
                if not ok:
                    break
                frames[name] = frame

            if len(frames) < len(caps):
                if loop_video and not save_path:   # xem video -> tua lại cả 4
                    for cap in caps.values():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("Hết dữ liệu hoặc mất kết nối camera.")
                break

            t = time.perf_counter()
            bev = pipeline(frames)
            dt = time.perf_counter() - t

            if save_path:
                if writer is None:
                    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                    h, w = bev.shape[:2]
                    writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        print("Không mở được VideoWriter, kiểm tra lại đường dẫn/codec")
                        break
                writer.write(bev)
                n_frames += 1

            show = fit_to_screen(bev, 720, 900)
            cv2.putText(show, f"{1 / max(dt, 1e-6):.1f} FPS", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(WINDOW, show)
            if cv2.waitKey(delay) & 0xFF in (ord("q"), 27):
                break
    finally:
        for cap in caps.values():
            cap.release()
        if writer is not None:
            writer.release()
            print(f"Đã lưu {n_frames} frame vào {save_path}")
        cv2.destroyAllWindows()


def video_demo(pipeline, video_path, save_path):
    folder = Path(video_path)
    caps = {}
    for name in settings.camera_names:
        video = next((folder / f"{name}.{ext}" for ext in VIDEO_EXTENSIONS
                      if (folder / f"{name}.{ext}").is_file()), None)
        if video is None:
            raise FileNotFoundError(f"Không tìm thấy video {name}.* trong {folder}")
        caps[name] = cv2.VideoCapture(str(video))
    fps = caps[settings.camera_names[0]].get(cv2.CAP_PROP_FPS) or 30
    capture_loop(pipeline, caps, save_path, loop_video=True, fps=fps)


def live_demo(pipeline, sources, resolution, save_path):
    if len(sources) != 4:
        raise ValueError("Cần 4 nguồn camera theo thứ tự: front back left right")
    caps = {}
    for name, src in zip(settings.camera_names, sources):
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được camera {name}: {src}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if resolution:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        caps[name] = cap
    capture_loop(pipeline, caps, save_path, loop_video=False, fps=25)


def parse_args():
    parser = argparse.ArgumentParser(description="Demo bev từ 4 camera")
    parser.add_argument("-y", "--yaml", required=True, help="folder chứa yaml, weights.png, masks.png")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-i", "--images", type=str, help="folder chứa 4 ảnh front/back/left/right")
    group.add_argument("-v", "--videos", type=str, help="folder chứa 4 video front/back/left/right")
    group.add_argument("-l", "--live", type=str, nargs=4, metavar="SRC",
                       help="4 index/url camera theo thứ tự front back left right")

    parser.add_argument("-ext", "--extension", default="jpg", help="đuôi file ảnh")
    parser.add_argument("-r", "--resolution", default=None, help="resolution camera live, vd 1280x720")
    parser.add_argument("-s", "--save", default=None, help="đường dẫn lưu kết quả (.png hoặc .mp4)")
    parser.add_argument("--no-luminance", action="store_true", help="tắt cân bằng độ sáng")
    parser.add_argument("--no-white-balance", action="store_true", help="tắt cân bằng trắng")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pipeline = BevPipeline(args.yaml, not args.no_luminance, not args.no_white_balance)

    if args.images is not None:
        images_demo(pipeline, args.images, args.extension, args.save)
    elif args.videos is not None:
        video_demo(pipeline, args.videos, args.save)
    else:
        resolution = tuple(int(x) for x in args.resolution.split("x")) if args.resolution else None
        live_demo(pipeline, args.live, resolution, args.save)

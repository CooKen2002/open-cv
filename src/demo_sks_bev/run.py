"""
Bước 4: chạy bev monitor. Dừng ngay nếu dữ liệu setup không khớp rig.json.

Ví dụ:
    python src/demo_sks_bev/run.py -y yaml/xe1
    python src/demo_sks_bev/run.py -y yaml/xe1 -s results/xe1/bev.mp4
    python src/demo_sks_bev/run.py -y yaml/xe1 -i assets/images/xe1      # tạm dùng nguồn khác
"""
import argparse
import os
import time

import cv2

from surround_view import RigError, display_image, load_rig
from surround_view.loader import load_birdview, load_camera_models, project_all
from surround_view.simple_gui import fit_to_screen
from surround_view.sources import (ResolutionError, add_source_args, apply_source_args, close_streams,
                                   open_streams)
from surround_view.utils import save_image

WINDOW = "BEV"


class BevPipeline(object):
    def __init__(self, rig, luminance=True, white_balance=True):
        self.models = load_camera_models(rig)
        self.birdview = load_birdview(rig, self.models)
        self.luminance = luminance
        self.white_balance = white_balance

    def __call__(self, frames):
        """frames: dict {cam: ảnh hoặc None nếu mất tín hiệu}."""
        return self.birdview.process(project_all(self.models, frames), self.luminance, self.white_balance)


class SignalWatcher(object):
    """Đọc 4 cam trực tiếp: cam lỗi trả None, báo mỗi khi trạng thái đổi."""

    def __init__(self, streams):
        self.streams = streams
        self.lost = set()

    def read(self):
        frames = {}
        for name, stream in self.streams.items():
            reason = "mất tín hiệu, đang thử kết nối lại"
            try:
                frames[name] = stream.read()
            except ResolutionError as e:
                frames[name], reason = None, str(e)
            if frames[name] is None and name not in self.lost:
                self.lost.add(name)
                print(f"[{name}] {reason}")
            elif frames[name] is not None and name in self.lost:
                self.lost.discard(name)
                print(f"[{name}] đã có tín hiệu lại")
        return frames


def show_images(pipeline, streams, save_path):
    bev = pipeline({name: s.wait_ready() for name, s in streams.items()})
    if save_path:
        save_image(save_path, bev)
        print(f"Đã lưu {save_path}")
    display_image(WINDOW, bev, max_w=720, max_h=900)
    cv2.destroyAllWindows()


def open_writer(path, bev, fps):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    h, w = bev.shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RigError(f"Không mở được file video {path}, kiểm tra lại đường dẫn/codec")
    return writer


def monitor(pipeline, streams, live, save_path, fps):
    """Vòng lặp hiển thị. q/Esc để thoát."""
    watcher = SignalWatcher(streams)
    writer, count = None, 0
    delay = 1 if live else max(1, int(1000 / fps))
    try:
        while True:
            if live:
                frames = watcher.read()
            else:
                frames = {name: s.read() for name, s in streams.items()}
                if any(f is None for f in frames.values()):
                    if save_path or count == 0:     # hết video
                        break
                    for s in streams.values():      # chỉ xem -> tua lại cả 4
                        s.rewind()
                    count = 0
                    continue
            t = time.perf_counter()
            bev = pipeline(frames)
            dt = time.perf_counter() - t
            count += 1
            if save_path:
                writer = writer or open_writer(save_path, bev, fps)
                writer.write(bev)
            show = fit_to_screen(bev, 720, 900)
            cv2.putText(show, f"{1 / max(dt, 1e-6):.1f} FPS", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(WINDOW, show)
            if cv2.waitKey(delay) & 0xFF in (ord("q"), 27):
                break
    finally:
        if writer is not None:
            writer.release()
            print(f"Đã lưu {count} frame vào {save_path}")
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Bước 4: chạy bev monitor")
    parser.add_argument("-y", "--yaml", required=True, help="folder của bộ cam, chứa rig.json")
    add_source_args(parser)
    parser.add_argument("-s", "--save", help="đường dẫn lưu kết quả (.png với ảnh, .mp4 với video/live)")
    parser.add_argument("--no-luminance", action="store_true", help="tắt cân bằng độ sáng")
    parser.add_argument("--no-white-balance", action="store_true", help="tắt cân bằng trắng")
    args = parser.parse_args()

    rig = apply_source_args(load_rig(args.yaml), args)
    pipeline = BevPipeline(rig, not args.no_luminance, not args.no_white_balance)
    streams = open_streams(rig)
    try:
        kind = rig.source["type"]
        if kind == "images":
            show_images(pipeline, streams, args.save)
            return
        if kind == "live":          # lúc khởi động phải đủ 4 cam và đúng resolution
            for stream in streams.values():
                stream.wait_ready()
        monitor(pipeline, streams, kind == "live", args.save, getattr(streams["front"], "fps", 25))
    finally:
        close_streams(streams)


if __name__ == "__main__":
    try:
        main()
    except RigError as e:
        raise SystemExit(f"Lỗi: {e}")

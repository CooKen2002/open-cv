"""Nguồn ảnh dùng chung cho cả 4 bước: ảnh, video hoặc camera trực tiếp."""
import glob
import os
import threading
import time

import cv2

from .param_settings import camera_names
from .rig import RigError

IMAGE_EXTENSIONS = ("jpg", "png", "jpeg", "bmp")
VIDEO_EXTENSIONS = ("mp4", "avi", "mov", "mkv")
MAX_ASPECT_ERROR = 0.01


class ResolutionError(RigError):
    pass


def fit_resolution(frame, resolution, name):
    """Đưa ảnh về đúng resolution trong rig.json. Khác tỉ lệ khung hình thì báo lỗi, không kéo giãn."""
    h, w = frame.shape[:2]
    if (w, h) == tuple(resolution):
        return frame
    tw, th = resolution
    if abs((w / h) / (tw / th) - 1) > MAX_ASPECT_ERROR:
        raise ResolutionError(f"[{name}] ảnh {w}x{h} khác tỉ lệ với resolution {tw}x{th} trong rig.json")
    return cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA if w > tw else cv2.INTER_LINEAR)


class Stream(object):
    """Một cam. read() trả về ảnh đúng resolution, hoặc None khi hết dữ liệu / mất tín hiệu."""

    def __init__(self, name, resolution):
        self.name = name
        self.resolution = resolution
        self._warned = False

    def read(self):
        frame = self._read_raw()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if (w, h) != tuple(self.resolution) and not self._warned:
            self._warned = True
            print(f"[{self.name}] ảnh {w}x{h}, resolution trong rig.json là "
                  f"{self.resolution[0]}x{self.resolution[1]}")
        return fit_resolution(frame, self.resolution, self.name)

    def wait_ready(self, timeout=10.0):
        """Đọc ảnh đầu tiên, báo lỗi nếu không có."""
        frame = self.read()
        if frame is None:
            raise RigError(f"[{self.name}] không đọc được ảnh nào")
        return frame

    def rewind(self):
        pass

    def close(self):
        pass


class ImageStream(Stream):
    """front.jpg, hoặc nhiều ảnh front_01.jpg, front_02.jpg... (dùng khi calibrate)."""

    def __init__(self, name, resolution, folder):
        super().__init__(name, resolution)
        self.files = []
        for ext in IMAGE_EXTENSIONS:
            single = os.path.join(folder, f"{name}.{ext}")
            if os.path.isfile(single):
                self.files.append(single)
        for ext in IMAGE_EXTENSIONS:
            self.files += sorted(glob.glob(os.path.join(glob.escape(folder), f"{name}_*.{ext}")))
        if not self.files:
            raise RigError(f"Không tìm thấy ảnh {name}.* trong {folder}")
        self.index = 0

    def _read_raw(self):
        if self.index >= len(self.files):
            return None
        path = self.files[self.index]
        self.index += 1
        image = cv2.imread(path)
        if image is None:
            raise RigError(f"Không đọc được ảnh {path}")
        return image

    def rewind(self):
        self.index = 0


class VideoStream(Stream):
    def __init__(self, name, resolution, folder):
        super().__init__(name, resolution)
        path = next((p for ext in VIDEO_EXTENSIONS
                     if os.path.isfile(p := os.path.join(folder, f"{name}.{ext}"))), None)
        if path is None:
            raise RigError(f"Không tìm thấy video {name}.* trong {folder}")
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RigError(f"Không mở được video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30

    def _read_raw(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def rewind(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def close(self):
        self.cap.release()


def open_live_capture(source, resolution):
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    return cap


class LiveStream(Stream):
    """Đọc cam ở luồng riêng, luôn giữ ảnh mới nhất, tự kết nối lại khi mất."""

    def __init__(self, name, resolution, source, opener=open_live_capture, stale_after=1.5, retry_after=2.0):
        super().__init__(name, resolution)
        self.source, self.opener = source, opener
        self.stale_after, self.retry_after = stale_after, retry_after
        self._frame, self._time = None, 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            cap = None
            try:
                cap = self.opener(self.source, self.resolution)
                while cap is not None and not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    with self._lock:
                        self._frame, self._time = frame, time.monotonic()
            except cv2.error as e:
                print(f"[{self.name}] lỗi đọc cam: {e}")
            finally:
                if cap is not None:
                    cap.release()
            with self._lock:
                self._frame = None
            self._stop.wait(self.retry_after)

    def _read_raw(self):
        with self._lock:
            # không trả ảnh cũ: hình đứng yên dễ bị hiểu nhầm là đang live
            if self._frame is None or time.monotonic() - self._time > self.stale_after:
                return None
            return self._frame.copy()

    def wait_ready(self, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            frame = self.read()
            if frame is not None:
                return frame
            time.sleep(0.05)
        raise RigError(f"[{self.name}] không nhận được ảnh từ cam {self.source} sau {timeout:.0f}s")

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


def open_stream(rig, name):
    resolution = rig.cameras[name].resolution
    kind = rig.source["type"]
    if kind == "live":
        return LiveStream(name, resolution, rig.source[name])
    folder = rig.source["path"]
    if not os.path.isdir(folder):
        raise RigError(f"Không tìm thấy thư mục nguồn: {folder}")
    return (ImageStream if kind == "images" else VideoStream)(name, resolution, folder)


def open_streams(rig, names=camera_names):
    streams = {}
    try:
        for name in names:
            streams[name] = open_stream(rig, name)
    except Exception:
        close_streams(streams)
        raise
    return streams


def close_streams(streams):
    for stream in streams.values():
        stream.close()


def add_source_args(parser):
    """-i / -v / -l: tạm dùng nguồn khác với rig.json."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-i", "--images", help="dùng folder ảnh thay cho nguồn trong rig.json")
    group.add_argument("-v", "--videos", help="dùng folder video thay cho nguồn trong rig.json")
    group.add_argument("-l", "--live", nargs=4, metavar="SRC",
                       help="dùng 4 index/url cam (front back left right) thay cho nguồn trong rig.json")


def apply_source_args(rig, args):
    if args.images:
        rig.source = {"type": "images", "path": args.images}
    elif args.videos:
        rig.source = {"type": "videos", "path": args.videos}
    elif args.live:
        rig.source = {"type": "live", **dict(zip(camera_names, args.live))}
    return rig

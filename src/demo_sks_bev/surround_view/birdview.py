import cv2
import numpy as np

from . import utils
from .param_settings import CAR_IMAGE_PATH, camera_names, corners


class BirdView(object):
    """
    Ghép 4 ảnh đã chiếu (front, back, left, right) thành ảnh bev.
    Bố cục:
        FL | F | FR
        L  | C | R
        BL | B | BR
    Bốn góc là vùng chồng lấn, trộn bằng ma trận trọng số (weights).
    Cam mất tín hiệu truyền None: vùng của nó để đen, góc liên quan dùng 100% cam còn lại.
    """

    def __init__(self, layout, weights, masks):
        """weights / masks: dict {góc: ma trận}. G là trọng số của cam trước/sau."""
        self.layout = layout
        self.weights = {k: np.repeat(np.float32(G)[:, :, None], 3, axis=2) for k, G in weights.items()}
        self.masks = masks
        self.image = np.zeros((layout.total_h, layout.total_w, 3), np.uint8)
        car = cv2.imread(CAR_IMAGE_PATH)
        if car is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh xe: {CAR_IMAGE_PATH}")
        self.car_image = cv2.resize(car, (layout.xr - layout.xl, layout.yb - layout.yt))

    def balance_luminance(self, frames):
        """Kéo màu 4 cam lại gần nhau dựa trên các góc chồng lấn của những cam còn tín hiệu."""
        ratio = {name: [] for name in camera_names}   # hệ số cần nhân để giống cam bên cạnh
        around = {}
        for corner, a, b in corners:
            if frames[a] is None or frames[b] is None:
                continue
            mask = self.masks[corner]
            mean_a = utils.channel_means(self.layout.corner_view(frames[a], a, corner), mask)
            mean_b = utils.channel_means(self.layout.corner_view(frames[b], b, corner), mask)
            r = mean_b / mean_a if (mean_a > 0).all() and (mean_b > 0).all() else np.ones(3)
            ratio[a].append(r)
            ratio[b].append(1 / r)
            around[corner] = r
        # đi hết một vòng 4 góc thì tích phải bằng 1, phần dư chia đều cho 4 cam
        loop = np.ones(3)
        if len(around) == 4:
            loop = (around["FR"] / around["FL"] * around["BL"] / around["BR"]) ** 0.25
        out = {}
        for name, frame in frames.items():
            if frame is None or not ratio[name]:
                out[name] = frame
                continue
            gains = loop * np.prod(ratio[name], axis=0) ** 0.5
            out[name] = cv2.merge([utils.adjust_luminance(ch, utils.soft_gain(g))
                                   for ch, g in zip(cv2.split(frame), gains)])
        return out

    def stitch(self, frames):
        self.image[:] = 0
        for side, name in zip("FBLR", ("front", "back", "left", "right")):
            if frames[name] is not None:
                self.layout.region(self.image, side)[:] = self.layout.middle_view(frames[name], name)
        for corner, a, b in corners:
            im_a, im_b = (None if frames[n] is None else self.layout.corner_view(frames[n], n, corner)
                          for n in (a, b))
            if im_a is None and im_b is None:
                continue
            if im_a is None or im_b is None:
                merged = im_b if im_a is None else im_a
            else:
                G = self.weights[corner]
                merged = (im_a * G + im_b * (1 - G)).astype(np.uint8)
            self.layout.region(self.image, corner)[:] = merged
        return self.image

    def draw_lost(self, frames):
        for side, name in zip("FBLR", ("front", "back", "left", "right")):
            if frames[name] is not None:
                continue
            region = self.layout.region(self.image, side)
            h, w = region.shape[:2]
            text = f"MAT TIN HIEU: {name.upper()}"
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)[0][0]
            scale = 0.85 * w / size
            cv2.rectangle(region, (4, 4), (w - 5, h - 5), (0, 0, 255), 6)
            cv2.putText(region, text, (int(0.075 * w), h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (0, 0, 255), max(1, int(2.5 * scale)))

    def process(self, frames, luminance=True, white_balance=True):
        """frames: dict {cam: ảnh đã chiếu+flip hoặc None}. Trả về ảnh bev mới."""
        if luminance:
            frames = self.balance_luminance(frames)
        self.stitch(frames)                 # vùng xe để đen nên không lọt vào cân bằng trắng
        if white_balance:
            self.image = utils.make_white_balance(self.image)
        self.layout.region(self.image, "C")[:] = self.car_image
        self.draw_lost(frames)
        return self.image.copy()


def compute_weights(layout, coverages):
    """
    coverages: dict {cam: vùng phủ sau flip}.
    Trả về dict {góc: dict(G, overlap, poly_a, poly_b, cover_a, cover_b)}.
    """
    out = {}
    for corner, a, b in corners:
        cover_a = np.ascontiguousarray(layout.corner_view(coverages[a], a, corner))
        cover_b = np.ascontiguousarray(layout.corner_view(coverages[b], b, corner))
        G, overlap, poly_a, poly_b = utils.get_weight_mask_matrix(cover_a, cover_b)
        out[corner] = dict(G=G, overlap=overlap, poly_a=poly_a, poly_b=poly_b,
                           cover_a=cover_a, cover_b=cover_b)
    return out

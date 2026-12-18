import numpy as np
import cv2

from . import param_settings as settings
from . import utils
from .param_settings import xl, xr, yt, yb
from .utils import FI, FII, FM, BIII, BIV, BM, LI, LIII, LM, RII, RIV, RM


class BirdView(object):
    """
    Ghép 4 ảnh đã chiếu (front, back, left, right) thành ảnh bev.
    Bố cục:
        FL | F | FR
        L  | C | R
        BL | B | BR
    Bốn góc là vùng chồng lấn, được trộn bằng ma trận trọng số (weights).
    """

    def __init__(self):
        self.image = np.zeros((settings.total_h, settings.total_w, 3), np.uint8)
        self.frames = None
        self.car_image = settings.car_image
        self.weights = None
        self.masks = None

    # ---------------- dữ liệu vào ----------------
    def update_frames(self, images):
        """`images`: dict {name: ảnh} hoặc list theo thứ tự front, back, left, right."""
        if isinstance(images, dict):
            self.frames = {name: images[name] for name in ("front", "back", "left", "right")}
        else:
            front, back, left, right = images
            self.frames = {"front": front, "back": back, "left": left, "right": right}
        return self

    def load_weights_and_masks(self, weights_image, masks_image):
        """Đọc weights.png / masks.png (RGBA, mỗi kênh là một góc)."""
        GMat = cv2.imread(weights_image, cv2.IMREAD_UNCHANGED)
        MMat = cv2.imread(masks_image, cv2.IMREAD_UNCHANGED)
        if GMat is None or MMat is None:
            raise FileNotFoundError(f"Không đọc được {weights_image} hoặc {masks_image}")
        # cv2 đọc theo thứ tự BGRA -> đổi về RGBA cho đúng kênh 0..3 lúc lưu
        GMat = cv2.cvtColor(GMat, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
        MMat = cv2.cvtColor(MMat, cv2.COLOR_BGRA2RGBA)
        self.weights = [np.stack((GMat[:, :, k],) * 3, axis=2) for k in range(4)]
        self.masks = [utils.convert_binary_to_bool(MMat[:, :, k]) for k in range(4)]
        return self

    def get_weights_and_masks(self, images):
        """Tính weights/masks từ 4 ảnh đã chiếu. Trả về (G, M) dạng HxWx4 để lưu."""
        self.update_frames(images)
        front, back = self.frames["front"], self.frames["back"]
        left, right = self.frames["left"], self.frames["right"]
        G0, M0 = utils.get_weight_mask_matrix(FI(front), LI(left))
        G1, M1 = utils.get_weight_mask_matrix(FII(front), RII(right))
        G2, M2 = utils.get_weight_mask_matrix(BIII(back), LIII(left))
        G3, M3 = utils.get_weight_mask_matrix(BIV(back), RIV(right))
        self.weights = [np.stack((G, G, G), axis=2) for G in (G0, G1, G2, G3)]
        self.masks = [(M / 255.0).astype(int) for M in (M0, M1, M2, M3)]
        return np.stack((G0, G1, G2, G3), axis=2), np.stack((M0, M1, M2, M3), axis=2)

    def merge(self, imA, imB, k):
        G = self.weights[k]
        return (imA * G + imB * (1 - G)).astype(np.uint8)

    # ---------------- các vùng của ảnh bev ----------------
    @property
    def FL(self):
        return self.image[:yt, :xl]

    @property
    def F(self):
        return self.image[:yt, xl:xr]

    @property
    def FR(self):
        return self.image[:yt, xr:]

    @property
    def BL(self):
        return self.image[yb:, :xl]

    @property
    def B(self):
        return self.image[yb:, xl:xr]

    @property
    def BR(self):
        return self.image[yb:, xr:]

    @property
    def L(self):
        return self.image[yt:yb, :xl]

    @property
    def R(self):
        return self.image[yt:yb, xr:]

    @property
    def C(self):
        return self.image[yt:yb, xl:xr]

    # ---------------- xử lý ----------------
    def stitch_all_parts(self):
        front, back = self.frames["front"], self.frames["back"]
        left, right = self.frames["left"], self.frames["right"]
        np.copyto(self.F, FM(front))
        np.copyto(self.B, BM(back))
        np.copyto(self.L, LM(left))
        np.copyto(self.R, RM(right))
        np.copyto(self.FL, self.merge(FI(front), LI(left), 0))
        np.copyto(self.FR, self.merge(FII(front), RII(right), 1))
        np.copyto(self.BL, self.merge(BIII(back), LIII(left), 2))
        np.copyto(self.BR, self.merge(BIV(back), RIV(right), 3))
        return self

    def copy_car_image(self):
        np.copyto(self.C, self.car_image)
        return self

    def make_luminance_balance(self):
        """Cân bằng độ sáng 4 camera dựa trên 4 vùng chồng lấn."""

        def tune(x):
            if x >= 1:
                return x * np.exp((1 - x) * 0.5)
            return x * np.exp((1 - x) * 0.8)

        m1, m2, m3, m4 = self.masks
        Fb, Fg, Fr = cv2.split(self.frames["front"])
        Bb, Bg, Br = cv2.split(self.frames["back"])
        Lb, Lg, Lr = cv2.split(self.frames["left"])
        Rb, Rg, Rr = cv2.split(self.frames["right"])

        ratio = utils.mean_luminance_ratio
        a = [ratio(RII(r), FII(f), m2) for r, f in ((Rb, Fb), (Rg, Fg), (Rr, Fr))]
        b = [ratio(BIV(bb), RIV(r), m4) for bb, r in ((Bb, Rb), (Bg, Rg), (Br, Rr))]
        c = [ratio(LIII(l), BIII(bb), m3) for l, bb in ((Lb, Bb), (Lg, Bg), (Lr, Br))]
        d = [ratio(FI(f), LI(l), m1) for f, l in ((Fb, Lb), (Fg, Lg), (Fr, Lr))]

        front_ch, back_ch, left_ch, right_ch = [], [], [], []
        for i, (Fc, Bc, Lc, Rc) in enumerate(((Fb, Bb, Lb, Rb), (Fg, Bg, Lg, Rg), (Fr, Br, Lr, Rr))):
            t = (a[i] * b[i] * c[i] * d[i]) ** 0.25
            x = tune(t / (d[i] / a[i]) ** 0.5)
            y = tune(t / (b[i] / c[i]) ** 0.5)
            z = tune(t / (c[i] / d[i]) ** 0.5)
            w = tune(t / (a[i] / b[i]) ** 0.5)
            front_ch.append(utils.adjust_luminance(Fc, x))
            back_ch.append(utils.adjust_luminance(Bc, y))
            left_ch.append(utils.adjust_luminance(Lc, z))
            right_ch.append(utils.adjust_luminance(Rc, w))

        self.frames = {
            "front": cv2.merge(front_ch),
            "back": cv2.merge(back_ch),
            "left": cv2.merge(left_ch),
            "right": cv2.merge(right_ch),
        }
        return self

    def make_white_balance(self):
        self.image = utils.make_white_balance(self.image)
        return self

    def process(self, images, luminance=True, white_balance=True):
        """Chạy toàn bộ: cân bằng sáng -> ghép -> cân bằng trắng -> chèn xe."""
        self.update_frames(images)
        if luminance:
            self.make_luminance_balance()
        self.stitch_all_parts()
        if white_balance:
            self.make_white_balance()
        self.copy_car_image()
        return self.image

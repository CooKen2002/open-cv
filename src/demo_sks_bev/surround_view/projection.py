"""Kiểm tra 4 điểm nguồn và tính ma trận chiếu. Dùng chung cho detect và GUI."""
import cv2
import numpy as np

from .fisheye_camera import depth_sign

POINT_LABELS = ("TR o trai", "TL o phai", "BR o trai", "BL o phai")
MIN_SIDE = 5.0           # px
MIN_AREA_RATIO = 0.005   # so với diện tích ảnh


def check_points(points, image_size):
    """Danh sách lỗi hình dạng (không dấu để vẽ được lên cửa sổ cv2). Rỗng = đạt."""
    missing = [str(i) for i, p in enumerate(points) if p is None]
    if missing:
        return ["thieu diem " + ", ".join(missing)]
    p = np.float64(points)
    if not np.isfinite(p).all():
        return ["toa do khong hop le"]
    for i in range(4):
        for j in range(i + 1, 4):
            if np.linalg.norm(p[i] - p[j]) < MIN_SIDE:
                return [f"diem {i} va {j} trung nhau"]
    if p[0, 0] >= p[1, 0] or p[2, 0] >= p[3, 0]:
        return ["sai thu tu trai/phai (0,2 ben trai; 1,3 ben phai)"]
    if p[0, 1] >= p[2, 1] or p[1, 1] >= p[3, 1]:
        return ["sai thu tu xa/gan (0,1 phia tren; 2,3 phia duoi)"]
    quad = p[[0, 1, 3, 2]]
    e = np.roll(quad, -1, axis=0) - quad
    n = np.roll(e, -1, axis=0)
    cross = (e[:, 0] * n[:, 1] - e[:, 1] * n[:, 0]) / (np.linalg.norm(e, axis=1) * np.linalg.norm(n, axis=1))
    if (cross < 0.02).any():
        return ["4 diem khong tao thanh tu giac loi (gan thang hang?)"]
    if cv2.contourArea(np.float32(quad)) < MIN_AREA_RATIO * image_size[0] * image_size[1]:
        return ["vung 4 diem qua nho"]
    return []


def solve(points, layout, camera_name, image_size):
    """Trả về (ma trận hoặc None, danh sách lỗi)."""
    problems = check_points(points, image_size)
    if problems:
        return None, problems
    dst = np.float32(layout.project_keypoints[camera_name])
    M = cv2.getPerspectiveTransform(np.float32(points), dst)
    if not np.isfinite(M).all() or abs(np.linalg.det(M)) < 1e-12:
        return None, ["ma tran chieu suy bien"]
    depth = depth_sign(M, layout.project_shapes[camera_name])
    if depth.min() * depth.max() <= 0:
        return None, ["vung bev vuot qua duong chan troi"]
    return M, []

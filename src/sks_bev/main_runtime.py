import os
import cv2
import numpy as np
from PIL import Image

import surround_view.sks_param_settings as settings
from surround_view.fisheye_camera import FisheyeCameraModel
from surround_view.simple_gui import display_image, PointSelector
from surround_view.birdview import BirdView


def collect_and_warp_src_quad(
    img: np.ndarray,
    dst_quad,
    bev_size=(720, 864),
    prev_warped=None,
    prev_warped_fn=None,
    window_name: str = "Chon 4 diem SRC",
    warped_window_name: str = "Warped Preview",
    prev_window_name: str = "Previous Warped",
    initial_points=None,
    hit_radius: int = 15,
):
    """
    Click chọn 4 điểm SRC trên `img`; khi đủ 4 điểm sẽ mở cửa sổ hiển thị `warped`.
    Khi đã có điểm, có thể click-giữ và kéo thả trực tiếp điểm để cập nhật `warped`
    và `prev_warped` theo thời gian thực.

    - `prev_warped`: ảnh tĩnh ban đầu (nếu chỉ muốn hiển thị nền trước đó).
    - `prev_warped_fn`: callable `(src_quad_or_None, warped_or_None) -> np.ndarray | None`
      để tính lại `prev_warped` realtime mỗi khi điểm/warped thay đổi.
    """
    if img is None:
        raise ValueError("Ảnh đầu vào `img` không hợp lệ (None).")

    points = []
    if initial_points is not None:
        points = [[float(x), float(y)] for x, y in list(initial_points)[:4]]

    dst_pts = np.asarray(dst_quad, dtype=np.float32)
    bev_w, bev_h = int(bev_size[0]), int(bev_size[1])
    state = {
        "drag_idx": None,
        "confirmed": False,
        "cancelled": False,
        "warped_shown": False,
        "prev_shown": False,
    }

    def render_prev(curr_src_quad, curr_warped):
        img_prev = None
        if prev_warped_fn is not None:
            img_prev = prev_warped_fn(curr_src_quad, curr_warped)
        elif prev_warped is not None:
            img_prev = prev_warped

        if img_prev is not None:
            cv2.namedWindow(prev_window_name, cv2.WINDOW_NORMAL)
            cv2.imshow(prev_window_name, img_prev)
            state["prev_shown"] = True

    def update_warped():
        curr_src_quad = [(round(x, 2), round(y, 2)) for x, y in points] if len(points) == 4 else None
        curr_warped = None

        if len(points) == 4:
            src_pts = np.asarray(points, dtype=np.float32)
            H, _ = cv2.findHomography(src_pts, dst_pts)
            if H is not None:
                curr_warped = cv2.warpPerspective(
                    img,
                    H,
                    (bev_w, bev_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                cv2.namedWindow(warped_window_name, cv2.WINDOW_NORMAL)
                cv2.imshow(warped_window_name, curr_warped)
                state["warped_shown"] = True
        elif state["warped_shown"]:
            try:
                cv2.destroyWindow(warped_window_name)
            except cv2.error:
                pass
            state["warped_shown"] = False

        # Cập nhật prev_warped ngay sau mỗi lần thay đổi điểm/warped
        render_prev(curr_src_quad, curr_warped)
        return curr_src_quad, curr_warped

    def find_nearest_point(x: float, y: float):
        best_idx = None
        best_dist = float(hit_radius)
        for idx, (px, py) in enumerate(points):
            d = float(np.hypot(x - px, y - py))
            if d <= best_dist:
                best_dist = d
                best_idx = idx
        return best_idx

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = find_nearest_point(x, y)
            if idx is not None:
                state["drag_idx"] = idx
                points[idx] = [float(x), float(y)]
                update_warped()
            elif len(points) < 4:
                points.append([float(x), float(y)])
                update_warped()

        elif event == cv2.EVENT_MOUSEMOVE:
            if state["drag_idx"] is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
                idx = state["drag_idx"]
                points[idx] = [float(x), float(y)]
                update_warped()

        elif event == cv2.EVENT_LBUTTONUP:
            if state["drag_idx"] is not None:
                idx = state["drag_idx"]
                points[idx] = [float(x), float(y)]
                state["drag_idx"] = None
                update_warped()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    update_warped()

    while True:
        canvas = img.copy()

        if len(points) >= 2:
            poly = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [poly], isClosed=(len(points) == 4), color=(0, 255, 0), thickness=2)

        for idx, (px, py) in enumerate(points):
            ix, iy = int(round(px)), int(round(py))
            is_active = (state["drag_idx"] == idx)
            color = (0, 255, 255) if is_active else (0, 0, 255)
            cv2.circle(canvas, (ix, iy), 8 if is_active else 6, color, -1)
            cv2.circle(canvas, (ix, iy), hit_radius, (255, 255, 0), 1)
            cv2.putText(
                canvas,
                f"P{idx} ({ix},{iy})",
                (ix + 10, iy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        hint = (
            f"Diem: {len(points)}/4 | Keo tha diem (realtime) | [R] Chon lai | [Enter/Space] Xong | [Esc/Q] Huy"
        )
        cv2.putText(canvas, hint, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow(window_name, canvas)

        key = cv2.waitKey(15) & 0xFF
        if key == ord("r") or key == ord("R"):
            points.clear()
            state["drag_idx"] = None
            update_warped()
        elif key in (13, 32):
            if len(points) == 4:
                state["confirmed"] = True
                break
        elif key in (27, ord("q"), ord("Q")):
            state["cancelled"] = True
            break

    try:
        cv2.destroyWindow(window_name)
        if state["warped_shown"]:
            cv2.destroyWindow(warped_window_name)
        if state["prev_shown"]:
            cv2.destroyWindow(prev_window_name)
    except cv2.error:
        pass

    if state["cancelled"] or not state["confirmed"] or len(points) != 4:
        return None, None

    src_quad, warped_final = update_warped()
    return src_quad, warped_final

def project(image, project_matrix, project_shape):
    result = cv2.warpPerspective(image, project_matrix, project_shape)
    return result

def flip(image, camera_name):
    if camera_name == "front":
        return image.copy()

    elif camera_name == "back":
        return image.copy()[::-1, ::-1, :]

    elif camera_name == "left":
        return cv2.transpose(image)[::-1]

    else:
        return np.flip(cv2.transpose(image), 1)
    
def get_matrix(src, dst):
    return

def main():
    camera_names = settings.camera_names
    images = [os.path.join(os.getcwd(), "assets/images/an1", name + ".jpg") for name in camera_names]

    project_shapes = settings.project_shapes
    project_keypoints = settings.project_keypoints

    projected = []

    # ANVT
    bev_h = settings.total_h
    bev_w = settings.total_w
    car_x1 = settings.xl
    car_x2 = settings.xr
    car_y1 = settings.yt
    car_y2 = settings.yb
    accumulated_bev = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)

    for image_file, name in zip(images, camera_names):
        print(project_shapes[name])
        img = cv2.imread(image_file)
        base_snapshot = accumulated_bev.copy()
        dst_points = project_keypoints[name]
        print(dst_points)
        
        # ANVT
        def make_live_prev(curr_src, curr_warped, base=base_snapshot):
            out = base.copy()
            if curr_warped is not None:
                mask = np.any(curr_warped > 0, axis=2)
                out[mask] = curr_warped[mask]
            # cv2.rectangle(out, (car_x1, car_y1), (car_x2, car_y2), (50, 50, 50), -1)
            return out if np.any(out > 0) else None
        
        src_quad, warped = collect_and_warp_src_quad(
            img=img,
            dst_quad=dst_points,
            bev_size=(bev_w, bev_h),
            # prev_warped_fn=None,
            prev_warped_fn=make_live_prev,
            window_name=f"{name} - SRC",
            warped_window_name=f"{name} - Warped",
            # warped_window_name=None,
            prev_window_name="Previous Warped (Realtime)",
        )

        if src_quad is not None and warped is not None:
            mask = np.any(warped > 0, axis=2)
            accumulated_bev[mask] = warped[mask]
            print(f"[{name}] src_quad = {src_quad}")
        
if __name__ == "__main__":
    main()
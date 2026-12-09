import os
import numpy as np
import cv2

def align_to_calibration_resolution(image, resolution):
    width, height = (int(value) for value in resolution)
    if image.shape[1] == width and image.shape[0] == height:
        return image
    interpolation = cv2.INTER_AREA if image.shape[1] > width or image.shape[0] > height else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)

def undistort(image, undistort_maps):
    image = align_to_calibration_resolution(image)
    result = cv2.remap(image, undistort_maps, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT)
    return result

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

def save_data(
    camera_file,
    camera_matrix,
    dist_coeffs,
    resolution,
    project_matrix,
    scale_xy,
    shift_xy,
):
    fs = cv2.FileStorage(camera_file, cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeffs)
    fs.write("resolution", resolution)
    fs.write("project_matrix", project_matrix)
    fs.write("scale_xy", np.float32(scale_xy))
    fs.write("shift_xy", np.float32(shift_xy))
    fs.release()
import numpy as np
import cv2
from . import param_settings as settings
class BirdView():
    def __init__(self):
        self.image = np.zeros((settings.total_h, settings.total_w, 3), np.uint8)
        
        self.frames = None
        self.car_image = settings.car_image

        self.weights = None
        self.masks = None
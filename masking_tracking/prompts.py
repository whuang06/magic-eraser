import cv2
import numpy as np


def auto_click(mask):
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return {"frame": 0, "points": [[int(x), int(y)]], "labels": [1]}


def click(x, y):
    return {"frame": 0, "points": [[x, y]], "labels": [1]}


def box(x0, y0, x1, y1, frame=0):
    return {"frame": frame, "box": [x0, y0, x1, y1]}

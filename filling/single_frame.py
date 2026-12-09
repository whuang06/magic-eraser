import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

CV_INPAINT = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}
XPHOTO = {"shiftmap": cv2.xphoto.INPAINT_SHIFTMAP,
          "fsr_fast": cv2.xphoto.INPAINT_FSR_FAST,
          "fsr_best": cv2.xphoto.INPAINT_FSR_BEST}


def fill_frame(img, mask, radius, algorithm):
    if algorithm in CV_INPAINT:
        return cv2.inpaint(img, mask.astype(np.uint8) * 255, radius, CV_INPAINT[algorithm])
    # xphoto marks the pixels to keep, not the hole; radius does not apply
    out = np.zeros_like(img)
    cv2.xphoto.inpaint(img, (~mask).astype(np.uint8) * 255, out, XPHOTO[algorithm])
    return out


def fill(frames, masks, radius=5, algorithm="telea"):
    # OpenCV releases the GIL, so threads fill frames in parallel
    one = lambda fm: fill_frame(fm[0], fm[1], radius, algorithm) if fm[1].any() else fm[0].copy()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(one, zip(frames, masks)))

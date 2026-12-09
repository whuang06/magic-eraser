import cv2
import numpy as np


def remove_small_blobs(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def fill_enclosed(mask):
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    return mask | (flood[1:-1, 1:-1] == 0)


def dilate(mask, px):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def refine(mask, min_blob_area=0, fill_holes=False, dilate_px=0):
    if min_blob_area > 0:
        mask = remove_small_blobs(mask, min_blob_area)
    if fill_holes:
        mask = fill_enclosed(mask)
    if dilate_px > 0:
        mask = dilate(mask, dilate_px)
    return mask


def refine_all(masks, **settings):
    return [refine(m, **settings) for m in masks]

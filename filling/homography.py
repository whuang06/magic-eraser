import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from filling.single_frame import fill_frame


def dilate(mask, px):
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def features(frames, masks, kind, n_features, mask_margin):
    det = cv2.SIFT_create(n_features) if kind == "sift" else cv2.ORB_create(n_features)
    out = []
    for img, mask in zip(frames, masks):
        # no keypoints on or near the object: it moves differently from the background
        keep = (~dilate(mask, mask_margin)).astype(np.uint8) * 255
        kp, des = det.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), keep)
        out.append((np.float32([k.pt for k in kp]), des))
    return out, cv2.NORM_L2 if kind == "sift" else cv2.NORM_HAMMING


def homography(a, b, norm, ratio, ransac_thresh, min_inliers):
    """3x3 matrix mapping pixel coordinates of frame a to frame b, or None if the match is weak."""
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return None
    pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < min_inliers:
        return None
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    if H is None or inliers.sum() < min_inliers:
        return None
    return H


def sample(img, sx, sy, width=1024):
    """Bilinear colors of img at points (sx, sy); remap needs maps narrower than 32767, so use rows."""
    n = len(sx)
    rows = -(-n // width)
    mx = np.zeros(rows * width, np.float32)
    my = np.zeros(rows * width, np.float32)
    mx[:n], my[:n] = sx, sy
    out = cv2.remap(img, mx.reshape(rows, width), my.reshape(rows, width), cv2.INTER_LINEAR)
    return out.reshape(-1, 3)[:n]


def propagate(frames, masks, features_kind="orb", n_features=2000, ratio=0.75, ransac_thresh=3.0,
              min_inliers=30, mask_margin=10, window=None, reduce="median", agree=None):
    """Copy background from frames aligned by homography; returns (frame, pixels still unknown) per frame."""
    n = len(frames)
    h, w = masks[0].shape
    feats, norm = features(frames, masks, features_kind, n_features, mask_margin)
    avoid = [dilate(m, mask_margin) for m in masks]
    pairs = [(t, s) for t in range(n) for s in range(t + 1, n) if window is None or s - t <= window]

    def match(pair):
        t, s = pair
        return pair, homography(feats[t], feats[s], norm, ratio, ransac_thresh, min_inliers)

    H = {}
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for (t, s), M in pool.map(match, pairs):
            if M is not None:
                H[t, s], H[s, t] = M, np.linalg.inv(M)

    def fill_one(t):
        hole = masks[t]
        if not hole.any():
            return frames[t].copy(), hole
        ys, xs = np.nonzero(hole)
        pts = np.stack([xs, ys], 1).astype(np.float32).reshape(-1, 1, 2)
        sources = sorted((s for s in range(n) if (t, s) in H), key=lambda s: abs(s - t))
        samples, valid = [], []
        for s in sources:
            sx, sy = cv2.perspectiveTransform(pts, H[t, s]).reshape(-1, 2).T
            inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
            xi = np.clip(np.round(sx).astype(int), 0, w - 1)
            yi = np.clip(np.round(sy).astype(int), 0, h - 1)
            valid.append(inside & ~avoid[s][yi, xi])
            samples.append(sample(frames[s], sx, sy))
        out, unknown = frames[t].copy(), hole.copy()
        if samples:
            S, V = np.stack(samples).astype(np.float32), np.stack(valid)
            seen = V.any(0)
            if reduce == "median":
                S[~V] = np.nan
                vals = np.nanmedian(S[:, seen], axis=0)
                if agree is not None:
                    # frames disagree where something moved through: take the nearest frame there
                    spread = np.nanmean(np.abs(S[:, seen] - vals).mean(2), axis=0)
                    nearest = S[:, seen][V[:, seen].argmax(0), np.arange(seen.sum())]
                    moving = spread > agree
                    vals[moving] = nearest[moving]
            else:  # nearest frame in time that shows the pixel
                first = V.argmax(0)
                vals = S[first, np.arange(S.shape[1])][seen]
            out[ys[seen], xs[seen]] = np.clip(np.round(vals), 0, 255).astype(np.uint8)
            unknown[ys[seen], xs[seen]] = False
        return out, unknown

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(fill_one, range(n)))


def fill(frames, masks, radius=5, algorithm="telea", **settings):
    return [fill_frame(img, unknown, radius, algorithm) if unknown.any() else img
            for img, unknown in propagate(frames, masks, **settings)]

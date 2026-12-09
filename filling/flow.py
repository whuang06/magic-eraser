import cv2
import numpy as np

from filling.single_frame import fill_frame


FARNEBACK = {"pyr_scale": 0.5, "levels": 3, "winsize": 15, "iterations": 3, "poly_n": 5, "poly_sigma": 1.2}


def compute_flow(src, dst, farneback):
    g_src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    g_dst = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(g_src, g_dst, None, flags=0, **farneback)


def complete_flow(flow, mask, dilate_px):
    if not mask.any():
        return flow
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    region = cv2.dilate(mask.astype(np.uint8), kernel)
    return np.dstack([cv2.inpaint(np.ascontiguousarray(flow[..., c]), region, 5, cv2.INPAINT_TELEA)
                      for c in range(2)])


def sample(img, flow, interp):
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], interp,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sweep(frames, masks, flows, order, step, max_hops=None):
    imgs = [f.astype(np.float32) for f in frames]
    ages = [np.where(m, np.inf, 0).astype(np.float32) for m in masks]
    for t in order:
        hole = ~np.isfinite(ages[t])
        if not hole.any():
            continue
        prev = t - step
        known_prev = np.isfinite(ages[prev]).astype(np.float32)
        ok = hole & (sample(known_prev, flows[t], cv2.INTER_LINEAR) > 0.999)
        age = sample(np.where(np.isfinite(ages[prev]), ages[prev], 0), flows[t], cv2.INTER_NEAREST)
        if max_hops is not None:
            ok &= age + 1 <= max_hops
        if not ok.any():
            continue
        color = sample(imgs[prev], flows[t], cv2.INTER_LINEAR)
        imgs[t][ok] = color[ok]
        ages[t][ok] = age[ok] + 1
    return imgs, ages


def merge(img_f, age_f, img_b, age_b):
    use_b = age_b < age_f
    tie = (age_f == age_b) & np.isfinite(age_f)
    out = img_f.copy()
    out[use_b] = img_b[use_b]
    out[tie] = 0.5 * (img_f[tie] + img_b[tie])
    unknown = ~np.isfinite(np.minimum(age_f, age_b))
    return out, unknown


def propagate(frames, masks, flow_dilate_px=15, max_hops=None, **farneback):
    """Copy background along the flow; returns (frame, pixels still unknown) per frame."""
    farneback = {**FARNEBACK, **farneback}
    n = len(frames)
    bwd = [None] + [complete_flow(compute_flow(frames[t], frames[t - 1], farneback), masks[t], flow_dilate_px)
                    for t in range(1, n)]
    fwd = [complete_flow(compute_flow(frames[t], frames[t + 1], farneback), masks[t], flow_dilate_px)
           for t in range(n - 1)] + [None]

    imgs_f, ages_f = sweep(frames, masks, bwd, range(1, n), step=1, max_hops=max_hops)
    imgs_b, ages_b = sweep(frames, masks, fwd, range(n - 2, -1, -1), step=-1, max_hops=max_hops)

    out = []
    for t in range(n):
        filled, unknown = merge(imgs_f[t], ages_f[t], imgs_b[t], ages_b[t])
        out.append((np.clip(filled, 0, 255).astype(np.uint8), unknown))
    return out


def fill(frames, masks, flow_dilate_px=15, max_hops=None, radius=5, algorithm="telea", **farneback):
    return [fill_frame(img, unknown, radius, algorithm) if unknown.any() else img
            for img, unknown in propagate(frames, masks, flow_dilate_px, max_hops, **farneback)]

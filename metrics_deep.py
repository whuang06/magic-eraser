from functools import lru_cache

import cv2
import numpy as np


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def _lpips_model():
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).to(_device()).eval()


@lru_cache(maxsize=1)
def _raft_model():
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    return raft_large(weights=Raft_Large_Weights.DEFAULT).to(_device()).eval()


def unload():
    import gc
    import torch
    _lpips_model.cache_clear()
    _raft_model.cache_clear()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_tensor(img):
    import torch
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].to(_device())


def region_crop(region, pad=16, min_size=64):
    ys, xs = np.where(region)
    if len(ys) == 0:
        return None
    h, w = region.shape
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    if y1 - y0 < min_size:
        c = (y0 + y1) // 2
        y0, y1 = max(0, c - min_size // 2), min(h, c + min_size // 2)
    if x1 - x0 < min_size:
        c = (x0 + x1) // 2
        x0, x1 = max(0, c - min_size // 2), min(w, c + min_size // 2)
    return slice(y0, y1), slice(x0, x1)


def lpips_mask(outputs, gts, regions):
    import torch
    model = _lpips_model()
    scores = []
    with torch.inference_mode():
        for out, gt, region in zip(outputs, gts, regions):
            crop = region_crop(region)
            if crop is not None:
                scores.append(float(model(_to_tensor(out[crop]), _to_tensor(gt[crop])).item()))
    return float(np.mean(scores)) if scores else float("nan")


def raft_flows(gts, cache=None):
    """Flow from frame t to t-1 for t = 1..n-1, cached since it only depends on the clean video."""
    if cache is not None and cache.exists():
        flows = np.load(cache)
        if len(flows) == len(gts) - 1:
            return flows.astype(np.float32)
    import torch
    import torch.nn.functional as F
    model = _raft_model()
    h, w = gts[0].shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    flows = []
    with torch.inference_mode():
        for t in range(1, len(gts)):
            a = F.pad(_to_tensor(gts[t]), (0, pw, 0, ph), mode="replicate")
            b = F.pad(_to_tensor(gts[t - 1]), (0, pw, 0, ph), mode="replicate")
            flows.append(model(a, b)[-1][0, :, :h, :w].permute(1, 2, 0).cpu().numpy().astype(np.float16))
    flows = np.stack(flows)
    if cache is not None:
        np.save(cache, flows)
    return flows.astype(np.float32)

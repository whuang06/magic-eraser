import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

DRIVER = Path("filling/diffueraser_driver.py")


def fill(frames, masks, mask_dilation=8, ref_stride=10, neighbor_length=10, subvideo_length=50,
         max_img_size=960, ckpt="2-Step", chunk=24, python=".venv-diffueraser/bin/python"):
    """I3e: DiffuEraser (ProPainter prior + video diffusion), run unmodified in its own environment."""
    work = Path(tempfile.mkdtemp(prefix="diffueraser_"))
    try:
        (work / "frames").mkdir()
        (work / "masks").mkdir()
        for i, (img, mask) in enumerate(zip(frames, masks)):
            cv2.imwrite(str(work / "frames" / f"{i:05d}.png"), img)
            cv2.imwrite(str(work / "masks" / f"{i:05d}.png"), mask.astype(np.uint8) * 255)
        cmd = [python, str(DRIVER), "--work", str(work), "--mask_dilation", str(mask_dilation),
               "--ref_stride", str(ref_stride), "--neighbor_length", str(neighbor_length),
               "--subvideo_length", str(subvideo_length), "--max_img_size", str(max_img_size), "--ckpt", ckpt, "--chunk", str(chunk)]
        subprocess.run(cmd, env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}, check=True)

        results = sorted((work / "out").glob("*.png"))
        if len(results) != len(frames):
            raise RuntimeError(f"DiffuEraser wrote {len(results)} frames, expected {len(frames)}")
        # it works at a size divisible by 8; resize back and keep its pixels only near the mask
        h, w = frames[0].shape[:2]
        rect = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        out = []
        for img, mask, r in zip(frames, masks, results):
            gen = cv2.resize(cv2.imread(str(r)), (w, h), interpolation=cv2.INTER_LINEAR)
            region = cv2.dilate(mask.astype(np.uint8), rect, iterations=mask_dilation) > 0
            filled = img.copy()
            filled[region] = gen[region]
            out.append(filled)
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)

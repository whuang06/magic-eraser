import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

SCRIPT = Path("third_party/ProPainter/inference_propainter.py")


def fill(frames, masks, mask_dilation=4, neighbor_length=10, ref_stride=10, subvideo_length=80,
         fp16=False, python=".venv-propainter/bin/python"):
    if not SCRIPT.exists():
        raise FileNotFoundError(f"{SCRIPT} missing: see README setup")

    tmp = Path(tempfile.mkdtemp(prefix="propainter_"))
    try:
        frames_dir, masks_dir, out_dir = tmp / "frames", tmp / "masks", tmp / "out"
        frames_dir.mkdir()
        masks_dir.mkdir()
        for i, (img, mask) in enumerate(zip(frames, masks)):
            cv2.imwrite(str(frames_dir / f"{i:05d}.png"), img)
            cv2.imwrite(str(masks_dir / f"{i:05d}.png"), mask.astype(np.uint8) * 255)

        cmd = [python, str(SCRIPT),
               "--video", str(frames_dir), "--mask", str(masks_dir), "--output", str(out_dir),
               "--mask_dilation", str(mask_dilation),
               "--neighbor_length", str(neighbor_length),
               "--ref_stride", str(ref_stride),
               "--subvideo_length", str(subvideo_length),
               "--save_frames"]
        if fp16:
            cmd.append("--fp16")
        env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
        subprocess.run(cmd, env=env, check=True)

        results = sorted((out_dir / "frames" / "frames").glob("*.png"))
        if len(results) != len(frames):
            raise RuntimeError(f"ProPainter wrote {len(results)} frames, expected {len(frames)}")

        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        out = []
        for img, mask, r in zip(frames, masks, results):
            region = cv2.dilate(mask.astype(np.uint8), cross, iterations=mask_dilation) > 0
            filled = img.copy()
            filled[region] = cv2.imread(str(r), cv2.IMREAD_COLOR)[region]
            out.append(filled)
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

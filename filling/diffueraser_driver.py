"""Runs inside .venv-diffueraser (called by filling/diffueraser.py); third_party code is not edited."""
import argparse
import os
import sys
from pathlib import Path

import cv2

ROOT = Path("third_party/DiffuEraser").resolve()


def write_video(path, imgs, fps):
    h, w = imgs[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    for img in imgs:
        writer.write(img)
    writer.release()


def read_video(path):
    cap, imgs = cv2.VideoCapture(str(path)), []
    while True:
        ok, img = cap.read()
        if not ok:
            return imgs
        imgs.append(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--mask_dilation", type=int, default=8)
    ap.add_argument("--ref_stride", type=int, default=10)
    ap.add_argument("--neighbor_length", type=int, default=10)
    ap.add_argument("--subvideo_length", type=int, default=50)
    ap.add_argument("--max_img_size", type=int, default=960)
    ap.add_argument("--ckpt", default="2-Step")
    ap.add_argument("--chunk", type=int, default=24, help="frames per diffusion pass (memory)")
    args = ap.parse_args()
    work = Path(args.work).resolve()

    frames = [cv2.imread(str(p)) for p in sorted((work / "frames").glob("*.png"))]
    masks = [cv2.imread(str(p)) for p in sorted((work / "masks").glob("*.png"))]
    write_video(work / "video.avi", frames, args.fps)
    write_video(work / "mask.avi", masks, args.fps)

    # DiffuEraser writes its videos with mp4v (lossy); make every writer lossless instead
    fourcc = cv2.VideoWriter_fourcc
    cv2.VideoWriter_fourcc = lambda *_: fourcc(*"FFV1")
    os.chdir(ROOT)
    sys.path[0] = str(ROOT)  # not filling/, whose diffueraser.py would shadow the package
    import torch
    from diffueraser.diffueraser import DiffuEraser
    from propainter.inference import Propainter, get_device

    device = get_device()
    # the ProPainter prior sees the whole clip; the diffusion pass runs in chunks to fit in memory
    Propainter("weights/propainter", device=device).forward(
        str(work / "video.avi"), str(work / "mask.avi"), str(work / "priori.avi"),
        video_length=len(frames) / args.fps, ref_stride=args.ref_stride,
        neighbor_length=args.neighbor_length, subvideo_length=args.subvideo_length,
        mask_dilation=args.mask_dilation)
    prior = read_video(work / "priori.avi")
    model = DiffuEraser(device, "weights/stable-diffusion-v1-5", "weights/sd-vae-ft-mse",
                        "weights/diffuEraser", ckpt=args.ckpt)

    (work / "out").mkdir(exist_ok=True)
    n_all, done = len(frames), 0
    while done < n_all:
        # DiffuEraser needs more than 22 frames per pass, so the last pass overlaps the one before
        start = min(done, max(0, n_all - args.chunk))
        part = slice(start, start + args.chunk)
        for name, imgs in (("video", frames), ("mask", masks), ("prior", prior)):
            write_video(work / f"chunk_{name}.avi", imgs[part], args.fps)
        n = len(frames[part])
        model.forward(str(work / "chunk_video.avi"), str(work / "chunk_mask.avi"), str(work / "chunk_prior.avi"),
                      str(work / "chunk_result.avi"), max_img_size=args.max_img_size,
                      video_length=n / args.fps, mask_dilation_iter=args.mask_dilation, guidance_scale=None)
        for i, img in enumerate(read_video(work / "chunk_result.avi")[:n]):
            if start + i >= done:
                cv2.imwrite(str(work / "out" / f"{start + i:05d}.png"), img)
        done = start + n
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()

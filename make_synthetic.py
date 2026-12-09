import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from run import clip_paths, load_config, write_frames, write_masks


def read_entries(path):
    entries = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4 and not parts[0].startswith("#"):
            entries.append({"name": parts[0], "object_clip": parts[1],
                            "object_id": int(parts[2]), "background_clip": parts[3]})
    return entries


def davis_frames(davis_root, clip):
    frames = sorted((davis_root / "JPEGImages" / "480p" / clip).glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No frames for DAVIS clip '{clip}' under {davis_root}")
    return frames


def object_mask(davis_root, clip, frame_name, object_id):
    # palette PNG (pixel = object id); cv2 would convert it to colors
    ann = np.array(Image.open(davis_root / "Annotations" / "480p" / clip / f"{frame_name}.png"))
    return ann == object_id


def build_clip(davis_root, entry, cfg):
    obj_frames = davis_frames(davis_root, entry["object_clip"])
    bg_frames = davis_frames(davis_root, entry["background_clip"])
    n = min(len(obj_frames), len(bg_frames), cfg["max_frames"])

    composites, cleans, masks = [], [], []
    for i in range(n):
        bg = cv2.imread(str(bg_frames[i]))
        obj = cv2.imread(str(obj_frames[i]))
        mask = object_mask(davis_root, entry["object_clip"], obj_frames[i].stem, entry["object_id"])

        h, w = bg.shape[:2]
        if obj.shape[:2] != (h, w):
            obj = cv2.resize(obj, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

        composites.append(np.where(mask[..., None], obj, bg))
        cleans.append(bg)
        masks.append(mask)

    if not masks[0].any():
        print(f"  WARNING: object not visible in frame 0 of {entry['name']}; "
              f"the auto-click prompt will fail. Pick a different pair.")

    paths = clip_paths(cfg, entry["name"])
    write_frames(paths["frames"], composites)
    write_frames(paths["gt_clean"], cleans)
    write_masks(paths["gt_masks"], masks)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--davis-root", default="DAVIS", help="Folder containing JPEGImages/ and Annotations/")
    ap.add_argument("--clips-file", help="Clip list to build (default: eval_clips from the config)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    davis_root = Path(args.davis_root)
    for entry in read_entries(args.clips_file or cfg["eval_clips"]):
        n = build_clip(davis_root, entry, cfg)
        print(f"  {entry['name']}: {n} frames")


if __name__ == "__main__":
    main()

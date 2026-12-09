import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from masking_tracking.grounding import mask_to_box
from make_synthetic import davis_frames, object_mask
from run import clip_paths, load_config, write_frames, write_masks


def read_entries(path):
    entries = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, clip, obj, prompt = line.split(maxsplit=3)
            entries.append({"name": name, "clip": clip, "object_ids": [int(i) for i in obj.split(",")],
                            "prompt": prompt})
    return entries


def build_clip(davis_root, entry, cfg):
    frames, masks = [], []
    for f in davis_frames(davis_root, entry["clip"])[:cfg["max_frames"]]:
        img = cv2.imread(str(f))
        objects = [object_mask(davis_root, entry["clip"], f.stem, k) for k in entry["object_ids"]]
        h = cfg["max_height"]
        if img.shape[0] > h:
            w = round(img.shape[1] * h / img.shape[0])
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            objects = [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for m in objects]
        frames.append(img)
        masks.append(np.logical_or.reduce(objects))
        if len(frames) == 1:
            first = objects
    paths = clip_paths(cfg, entry["name"])
    write_frames(paths["frames"], frames)
    write_masks(paths["gt_masks"], masks)
    if len(first) > 1:
        # per-object boxes on frame 0, to count objects found (I6)
        (paths["gt_masks"].parent / "gt_boxes.json").write_text(json.dumps([mask_to_box(m) for m in first if m.any()]))
    return len(frames)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--davis-root", default="DAVIS")
    ap.add_argument("--clips-file", default="configs/real_clips.txt")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    for entry in read_entries(args.clips_file):
        print(f"  {entry['name']}: {build_clip(Path(args.davis_root), entry, cfg)} frames")


if __name__ == "__main__":
    main()

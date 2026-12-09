import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from masking_tracking.grounding import box_iou, mask_to_box
from run import clip_paths, list_images, load_config, read_clip_list

COLUMNS = ["version", "clip", "n_frames", "J", "F", "JF", "psnr", "psnr_mask", "ssim",
           "flicker", "flicker_ref", "lpips_mask", "flicker_raft", "flicker_raft_ref",
           "grounding_iou", "grounding_hit",
           "n_objects", "objects_found", "objects_extra", "spf_ground", "spf_track", "spf_fill", "spf_total", "timestamp"]
PSNR_CAP = 100.0


def jaccard(pred, gt):
    union = (pred | gt).sum()
    return 1.0 if union == 0 else float((pred & gt).sum() / union)


def object_counts(chosen, gt_boxes):
    found = sum(any(box_iou(c, g) > 0.5 for c in chosen) for g in gt_boxes)
    extra = sum(not any(box_iou(c, g) > 0.5 for g in gt_boxes) for c in chosen)
    return {"n_objects": len(gt_boxes), "objects_found": found, "objects_extra": extra}


def boundary(mask):
    m = mask.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def boundary_f(pred, gt, tol_frac):
    bp, bg = boundary(pred), boundary(gt)
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    r = max(1, round(tol_frac * math.hypot(*pred.shape)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    precision = (bp & (cv2.dilate(bg.astype(np.uint8), disk) > 0)).sum() / bp.sum()
    recall = (bg & (cv2.dilate(bp.astype(np.uint8), disk) > 0)).sum() / bg.sum()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def psnr(a, b, region=None):
    diff = a.astype(np.float64) - b.astype(np.float64)
    if region is not None:
        if not region.any():
            return PSNR_CAP
        diff = diff[region]
    mse = np.mean(diff ** 2)
    return PSNR_CAP if mse == 0 else min(PSNR_CAP, 10 * math.log10(255.0 ** 2 / mse))


def warp(img, flow):
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def farneback_flows(gts):
    gray = [cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) for g in gts]
    return [cv2.calcOpticalFlowFarneback(gray[t], gray[t - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            for t in range(1, len(gts))]


def flicker(outputs, gts, regions, flows):
    out_scores, ref_scores = [], []
    for t in range(1, len(outputs)):
        if not regions[t].any():
            continue
        for seq, scores in ((outputs, out_scores), (gts, ref_scores)):
            diff = np.abs(seq[t].astype(np.float32) - warp(seq[t - 1], flows[t - 1]).astype(np.float32))
            scores.append(float(diff[regions[t]].mean()))
    mean = lambda s: float(np.mean(s)) if s else float("nan")
    return mean(out_scores), mean(ref_scores)


def fill_scores(outputs, gts, regions, deep=True, raft_cache=None):
    row = {"psnr": np.mean([psnr(o, g) for o, g in zip(outputs, gts)]),
           "psnr_mask": np.mean([psnr(o, g, r) for o, g, r in zip(outputs, gts, regions)]),
           "ssim": np.mean([structural_similarity(g, o, channel_axis=2, data_range=255)
                            for o, g in zip(outputs, gts)])}
    row["flicker"], row["flicker_ref"] = flicker(outputs, gts, regions, farneback_flows(gts))
    if deep:
        import metrics_deep
        row["lpips_mask"] = metrics_deep.lpips_mask(outputs, gts, regions)
        row["flicker_raft"], row["flicker_raft_ref"] = flicker(
            outputs, gts, regions, metrics_deep.raft_flows(gts, raft_cache))
    return row


def evaluate_clip(cfg, clip):
    paths = clip_paths(cfg, clip)
    ev = cfg.get("evaluation", {})
    names = [p.name for p in list_images(paths["inpainted"])]
    row = {"version": cfg["version"], "clip": clip, "n_frames": len(names)}

    if paths["timing"].exists():
        timing = json.loads(paths["timing"].read_text())
        for stage in ("ground", "track", "fill"):
            if stage in timing:
                row[f"spf_{stage}"] = timing[stage]["sec_per_frame"]
        row["spf_total"] = sum(row.get(f"spf_{s}", 0) for s in ("ground", "track", "fill"))

    if not paths["gt_masks"].exists():
        return row

    gt_names = [p.name for p in list_images(paths["gt_masks"])]
    read = lambda p: cv2.imread(str(p), cv2.IMREAD_COLOR)
    read_mask = lambda p: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127
    gt_boxes = paths["gt_masks"].parent / "gt_boxes.json"
    if paths["boxes"].exists() and gt_boxes.exists():
        found = json.loads(paths["boxes"].read_text())
        chosen = found.get("boxes") or ([found["box"]] if found["box"] else [])
        row.update(object_counts(chosen, json.loads(gt_boxes.read_text())))
        row["grounding_hit"] = int(row["objects_found"] == row["n_objects"])
    elif paths["boxes"].exists():
        box = json.loads(paths["boxes"].read_text())["box"]
        row["grounding_iou"] = box_iou(box, mask_to_box(read_mask(paths["gt_masks"] / gt_names[0]))) if box else 0.0
        row["grounding_hit"] = int(row["grounding_iou"] > 0.5)
    r = ev.get("region_dilation", 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    has_clean = paths["gt_clean"].exists()

    Js, Fs, outputs, gts, regions = [], [], [], [], []
    for name, gt_name in zip(names, gt_names):
        gt_mask = read_mask(paths["gt_masks"] / gt_name)
        pred = read_mask(paths["masks"] / name)
        Js.append(jaccard(pred, gt_mask))
        Fs.append(boundary_f(pred, gt_mask, ev.get("boundary_tolerance", 0.008)))
        if not has_clean:
            continue
        outputs.append(read(paths["inpainted"] / name))
        gts.append(read(paths["gt_clean"] / gt_name))
        regions.append(cv2.dilate(gt_mask.astype(np.uint8), kernel) > 0)

    row.update(J=np.mean(Js), F=np.mean(Fs), JF=(np.mean(Js) + np.mean(Fs)) / 2)
    if has_clean:
        row.update(fill_scores(outputs, gts, regions, ev.get("deep_metrics", True),
                               raft_cache=paths["frames"].parent / "raft_flow.npy"))
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}


def upsert_rows(csv_path, new_rows):
    rows = []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    keys = {(r["version"], r["clip"]) for r in new_rows}
    rows = [r for r in rows if (r["version"], r["clip"]) not in keys]
    stamp = datetime.now().isoformat(timespec="seconds")
    rows += [{**r, "timestamp": stamp} for r in new_rows]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def run(cfg, clips):
    rows = []
    for clip in clips:
        row = evaluate_clip(cfg, clip)
        rows.append(row)
        if "psnr" in row:
            deep = (f"  LPIPS(mask)={row['lpips_mask']:.3f}  flicker_raft={row['flicker_raft']:.2f}"
                    if "lpips_mask" in row else "")
            print(f"  [eval]   {clip}: J&F={row['JF']:.3f}  PSNR(mask)={row['psnr_mask']:.2f}  "
                  f"SSIM={row['ssim']:.3f}  flicker={row['flicker']:.2f} (ref {row['flicker_ref']:.2f}){deep}")
        elif "JF" in row:
            print(f"  [eval]   {clip}: J&F={row['JF']:.3f}")
    upsert_rows(Path(cfg["results_csv"]), rows)
    if cfg.get("evaluation", {}).get("deep_metrics", True):
        import metrics_deep
        metrics_deep.unload()

    counted = [r for r in rows if "n_objects" in r]
    if counted:
        print(f"== objects found: {sum(r['objects_found'] for r in counted)}/{sum(r['n_objects'] for r in counted)}, "
              f"extra: {sum(r['objects_extra'] for r in counted)} ==")
    hits = [r["grounding_hit"] for r in rows if "grounding_hit" in r]
    if hits:
        print(f"== grounding hit rate: {sum(hits)}/{len(hits)} ==")
    tracked = [r for r in rows if "JF" in r and "psnr" not in r]
    if tracked:
        print(f"== {cfg['version']} mean J&F over {len(tracked)} real clips: "
              f"{np.mean([r['JF'] for r in tracked]):.3f} ==")
    scored = [r for r in rows if "psnr" in r]
    if scored:
        mean = lambda k: sum(r.get(k, float("nan")) for r in scored) / len(scored)
        print(f"== {cfg['version']} mean over {len(scored)} clips: J&F={mean('JF'):.3f}  "
              f"PSNR(mask)={mean('psnr_mask'):.2f}  LPIPS(mask)={mean('lpips_mask'):.3f}  "
              f"SSIM={mean('ssim'):.3f}  flicker_raft={mean('flicker_raft'):.2f}  "
              f"s/frame={mean('spf_total'):.2f} ==")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--overlay", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overlay)
    run(cfg, args.clips or read_clip_list(cfg["eval_clips"]))


if __name__ == "__main__":
    main()

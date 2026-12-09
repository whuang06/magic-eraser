import argparse
import copy
import csv
import hashlib
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

import filling
from evaluate import boundary_f, fill_scores, jaccard
from masking_tracking import refine
from run import (clip_paths, get_prompt, list_images, load_config, read_clip_list, read_frames,
                 read_masks, stage_done, track, write_masks)

COLUMNS = ["sweep", "variant", "clip", "masks", "n_frames", "JF", "psnr", "psnr_mask", "ssim",
           "flicker", "flicker_ref", "lpips_mask", "flicker_raft", "flicker_raft_ref", "spf_fill", "timestamp"]
SUMMARY = ["lpips_mask", "psnr_mask", "flicker_raft", "ssim", "spf_fill"]


def parse_value(v):
    return None if v.lower() == "none" else yaml.safe_load(v)


def set_key(cfg, key, value):
    *parents, leaf = key.split(".")
    node = cfg
    for k in parents:
        node = node.setdefault(k, {})
    node[leaf] = value


def get_key(cfg, key):
    node = cfg
    for k in key.split("."):
        if not isinstance(node, dict) or k not in node:
            raise KeyError(f"{key} is not in the config; add its current value there before sweeping it")
        node = node[k]
    return node


def tracked_masks(cfg, clip, paths, frames):
    """SAM 2 masks, cached by everything that affects them so each clip is tracked once."""
    seg = cfg["segmentation"]
    prompt = get_prompt(paths)
    key = hashlib.sha1(json.dumps([seg, prompt, len(frames)], sort_keys=True).encode()).hexdigest()[:12]
    cache = Path(cfg["runs_root"]) / "_cache" / "track" / clip / key
    if stage_done(cache, len(frames)):
        return read_masks(cache, len(frames))
    masks = track(seg, frames, [prompt])
    write_masks(cache, masks)
    return masks


def load_clips(cfg, clips, masks_from):
    r = cfg.get("evaluation", {}).get("region_dilation", 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    data = {}
    for clip in clips:
        paths = clip_paths(cfg, clip)
        frames = read_frames(paths["frames"], cfg["max_frames"])
        gt_masks = read_masks(paths["gt_masks"], len(frames))
        masks = gt_masks if masks_from == "oracle" else tracked_masks(cfg, clip, paths, frames)
        data[clip] = {
            "frames": frames,
            "masks": masks,
            "gt_masks": gt_masks,
            "cleans": read_frames(paths["gt_clean"], len(frames)),
            "regions": [cv2.dilate(m.astype(np.uint8), kernel) > 0 for m in gt_masks],
            "raft_cache": paths["frames"].parent / "raft_flow.npy",
        }
        print(f"  [load]   {clip}: {len(frames)} frames, {masks_from} masks")
    return data


def score_variant(cfg, data, masks_from):
    tol = cfg.get("evaluation", {}).get("boundary_tolerance", 0.008)
    settings = dict(cfg["fill"])
    method = settings.pop("method")
    rows = []
    for clip, d in data.items():
        refined = refine.refine_all(d["masks"], **(cfg.get("refine") or {}))
        start = time.perf_counter()
        filled = filling.fill(d["frames"], refined, method, **settings)
        spf = (time.perf_counter() - start) / len(filled)
        row = {"clip": clip, "masks": masks_from, "n_frames": len(filled), "spf_fill": spf,
               **fill_scores(filled, d["cleans"], d["regions"], raft_cache=d["raft_cache"])}
        if masks_from != "oracle":
            J = np.mean([jaccard(p, g) for p, g in zip(d["masks"], d["gt_masks"])])
            F = np.mean([boundary_f(p, g, tol) for p, g in zip(d["masks"], d["gt_masks"])])
            row["JF"] = (J + F) / 2
        rows.append({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    return rows


def mean_row(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in SUMMARY}


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def pick_best(results, flicker_max):
    """Lowest LPIPS mask among variants whose RAFT flicker is no worse than flicker_max."""
    ok = {v: m for v, m in results.items() if m["flicker_raft"] <= flicker_max + 1e-9}
    return min(ok, key=lambda v: (ok[v]["lpips_mask"], -ok[v]["psnr_mask"])) if ok else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--overlay", nargs="*", default=[])
    ap.add_argument("--param", nargs="+", action="append", required=True, metavar=("KEY", "VALUE"),
                    help="e.g. --param fill.max_hops 1 3 5 none (repeat for more keys)")
    ap.add_argument("--search", choices=["grid", "coord"], default="grid",
                    help="grid: every combination; coord: one key at a time, keeping the best of the others")
    ap.add_argument("--rounds", type=int, default=2, help="passes over the keys for --search coord")
    ap.add_argument("--masks", choices=["oracle", "sam2"], default="oracle")
    ap.add_argument("--clips-file", default="configs/dev_clips.txt")
    ap.add_argument("--reference", help="config whose RAFT flicker is the limit (default: --config itself)")
    ap.add_argument("--name", help="sweep name in tuning.csv (default: <version>-<timestamp>)")
    ap.add_argument("--out", default="results/tuning.csv")
    ap.add_argument("--save-best", metavar="CONFIG", help="write the config with the best variant, e.g. configs/I3a-tuned.yaml")
    args = ap.parse_args(argv)

    base = load_config(args.config, args.overlay)
    grid = {p[0]: [parse_value(v) for v in p[1:]] for p in args.param}
    sweep = args.name or f"{base['version']}-{datetime.now():%Y%m%d-%H%M%S}"
    data = load_clips(base, read_clip_list(args.clips_file), args.masks)
    out = Path(args.out)
    results, configs = {}, {}

    def evaluate(cfg):
        variant = ",".join(f"{k}={get_key(cfg, k)}" for k in grid)
        if variant not in results:
            rows = score_variant(cfg, data, args.masks)
            stamp = datetime.now().isoformat(timespec="seconds")
            append_rows(out, [{"sweep": sweep, "variant": variant, "timestamp": stamp, **r} for r in rows])
            results[variant] = mean_row(rows)
            configs[variant] = cfg
            m = results[variant]
            print(f"  [sweep]  {variant}: LPIPS(mask)={m['lpips_mask']:.4f}  PSNR(mask)={m['psnr_mask']:.2f}  "
                  f"flicker_raft={m['flicker_raft']:.2f}  fill s/frame={m['spf_fill']:.3f}")
        return variant

    start_variant = evaluate(base)
    if args.reference:
        ref = load_config(args.reference)
        flicker_max = mean_row(score_variant(ref, data, args.masks))["flicker_raft"]
        print(f"  [ref]    {ref['version']}: flicker_raft={flicker_max:.2f}")
    else:
        flicker_max = results[start_variant]["flicker_raft"]

    if args.search == "grid":
        for combo in itertools.product(*grid.values()):
            cfg = copy.deepcopy(base)
            for k, v in zip(grid, combo):
                set_key(cfg, k, v)
            evaluate(cfg)
    else:
        best_cfg = copy.deepcopy(base)
        for _ in range(args.rounds):
            for key, values in grid.items():
                tried = {}
                for v in values:
                    cfg = copy.deepcopy(best_cfg)
                    set_key(cfg, key, v)
                    tried[evaluate(cfg)] = cfg
                best = pick_best({v: results[v] for v in tried}, flicker_max)
                if best:
                    best_cfg = tried[best]

    print(f"\n== {sweep}: {len(results)} variants on {len(data)} clips ({args.masks} masks); "
          f"flicker limit {flicker_max:.2f} ==")
    ranked = sorted(results, key=lambda v: results[v]["lpips_mask"])
    print(f"{'variant':<60}" + "".join(f"{k:>14}" for k in SUMMARY))
    for v in ranked:
        flag = "" if results[v]["flicker_raft"] <= flicker_max + 1e-9 else "  (flicker over limit)"
        print(f"{v:<60}" + "".join(f"{results[v][k]:>14.4f}" for k in SUMMARY) + flag)
    best = pick_best(results, flicker_max)
    print(f"\nBest: {best}" if best else "\nNo variant within the flicker limit.")
    if best and args.save_best:
        save_config(configs[best], args.save_best)
        print(f"Saved {args.save_best}")


def save_config(cfg, path):
    cfg = {k: v for k, v in copy.deepcopy(cfg).items() if not k.startswith("_")}
    cfg["version"] = Path(path).stem
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main()

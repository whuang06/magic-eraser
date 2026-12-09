import argparse
import csv
import json
from pathlib import Path

from evaluate import object_counts
from masking_tracking import grounding
from run import clip_paths, load_config, read_clip_list, read_frames, read_masks


def first_frame(cfg, clip):
    return read_frames(clip_paths(cfg, clip)["frames"], 1)[0]


def single_rows(configs, clips, prompts):
    rows = []
    for path in configs:
        cfg = load_config(path)
        hits = []
        for clip in clips:
            gt = grounding.mask_to_box(read_masks(clip_paths(cfg, clip)["gt_masks"], 1)[0])
            dets = grounding.find(first_frame(cfg, clip), prompts[clip], cfg["grounding"])
            iou = grounding.box_iou(dets[0]["box"], gt) if dets else 0.0
            hits.append(iou > 0.5)
            rows.append({"variant": cfg["version"], "clip": clip, "prompt": prompts[clip],
                         "iou": round(iou, 3), "hit": int(iou > 0.5), "n_candidates": len(dets)})
        grounding.unload()
        print(f"{cfg['version']:10s} hit rate {sum(hits)}/{len(hits)}  " + " ".join("." if h else "x" for h in hits))
    return rows


def multi_rows(config, clips, prompts, min_scores):
    cfg = load_config(config)
    multi = cfg["grounding"].get("multi", {})
    dets = {clip: grounding.find(first_frame(cfg, clip), prompts[clip], cfg["grounding"]) for clip in clips}
    grounding.unload()
    rows = []
    for t in min_scores:
        batch = []
        for clip in clips:
            gt = json.loads((clip_paths(cfg, clip)["gt_masks"].parent / "gt_boxes.json").read_text())
            chosen = [d["box"] for d in grounding.select_all(dets[clip], **{**multi, "min_score": t})]
            batch.append({"min_score": t, "clip": clip, "prompt": prompts[clip], **object_counts(chosen, gt)})
        found, n, extra = (sum(r[k] for r in batch) for k in ("objects_found", "n_objects", "objects_extra"))
        print(f"min_score {t:.2f}: found {found}/{n} objects, {extra} extra")
        rows += batch
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--clips-file", default="configs/real_dev_clips.txt")
    ap.add_argument("--out", default="results/grounding_dev.csv")
    ap.add_argument("--multi-min-scores", type=float, nargs="+", help="I6: count objects found per min_score")
    args = ap.parse_args(argv)

    clips = read_clip_list(args.clips_file)
    prompts = grounding.read_prompts(args.clips_file)
    rows = (multi_rows(args.configs[0], clips, prompts, args.multi_min_scores) if args.multi_min_scores
            else single_rows(args.configs, clips, prompts))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

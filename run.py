import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import filling
from masking_tracking import grounding, prompts, redetect, refine, sam2_tracker

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def merge(base, extra):
    for k, v in extra.items():
        base[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def load_config(path, overlays=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for o in overlays:
        with open(o) as f:
            merge(cfg, yaml.safe_load(f))
    cfg["_config_path"] = str(path)
    return cfg


def read_clip_list(path):
    names = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line.split()[0])
    return names


def clip_paths(cfg, clip):
    data = {k: Path(v.format(clip=clip)) for k, v in cfg["data"].items()}
    run = Path(cfg["runs_root"]) / cfg["version"] / clip
    return {
        **data,
        "run": run,
        "used_prompt": run / "prompt.json",
        "boxes": run / "boxes.json",
        "masks": run / "masks",
        "masks_refined": run / "masks_refined",
        "inpainted": run / "inpainted",
        "result_video": run / "result.mp4",
        "side_by_side": run / "side_by_side.mp4",
        "timing": run / "timing.json",
    }


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def stage_done(folder, n):
    return folder.exists() and len(list_images(folder)) >= n


def read_frames(folder, n=None):
    return [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in list_images(folder)[:n]]


def read_masks(folder, n=None):
    return [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in list_images(folder)[:n]]


def write_frames(folder, imgs):
    folder.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(imgs):
        cv2.imwrite(str(folder / f"{i:05d}.png"), img)


def write_masks(folder, masks):
    write_frames(folder, [m.astype(np.uint8) * 255 for m in masks])


def extract_video(path, max_frames, max_height):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if h > max_height:
            frame = cv2.resize(frame, (round(w * max_height / h), max_height), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {path}")
    return frames


def overlay_mask(img, mask, color=(0, 0, 255), alpha=0.5):
    out = img.copy()
    out[mask] = ((1 - alpha) * img[mask] + alpha * np.array(color)).astype(np.uint8)
    return out


def write_video(path, imgs, fps):
    h, w = imgs[0].shape[:2]
    tmp = path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for img in imgs:
        writer.write(img)
    writer.release()
    # mp4v doesn't play in browsers; re-encode to H.264 when ffmpeg is available
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(path)],
                       check=True)
        tmp.unlink()
    else:
        tmp.replace(path)


def uses_grounding(cfg):
    return bool(cfg.get("grounding", {}).get("method"))


def get_text(cfg, paths, clip, text=None):
    if text:
        return text
    if paths["prompt"].exists() and "text" in (saved := json.loads(paths["prompt"].read_text())):
        return saved["text"]
    prompts_file = cfg["grounding"].get("prompts_file")
    if prompts_file and clip in (found := grounding.read_prompts(prompts_file)):
        return found[clip]
    raise ValueError(f"No text prompt for {clip}: pass --text or add it to {cfg['grounding'].get('prompts_file')}")


def ground_clip(cfg, clip, text=None, overwrite=False):
    paths = clip_paths(cfg, clip)
    if paths["boxes"].exists() and not overwrite:
        return json.loads(paths["boxes"].read_text())
    g = cfg["grounding"]
    text = get_text(cfg, paths, clip, text)
    frames = list_images(paths["frames"])[:cfg["max_frames"]]
    read = lambda f: cv2.imread(str(f), cv2.IMREAD_COLOR)
    start = time.perf_counter()
    dets = grounding.find(read(frames[0]), text, g)
    every = (g.get("redetect") or {}).get("every")
    keyframes = {str(k): grounding.find(read(frames[k]), text, g)[:5]
                 for k in range(every, len(frames), every)} if every else None
    seconds = time.perf_counter() - start

    best = dets[0] if dets else None
    result = {"text": text, "box": best["box"] if best else None,
              "score": best["score"] if best else None, "candidates": dets[:10]}
    if g.get("multi") and dets and grounding.is_plural(text):
        objects = grounding.select_all(dets, **g["multi"])
        result.update(multi=True, boxes=[d["box"] for d in objects], scores=[d["score"] for d in objects])
    dis = g.get("disambiguate")
    if dis and dets and not result.get("multi"):
        choices = dets[:dis.get("max_choices", 3)]
        result.update(choices=choices, ambiguous=grounding.is_ambiguous(choices, dis.get("ratio", 0.7)))
        if result["ambiguous"] and dis.get("simulate_user") and paths["gt_masks"].exists():
            # benchmark stand-in for the user: the choice on the true object
            gt = grounding.mask_to_box(read_masks(paths["gt_masks"], 1)[0])
            k = int(np.argmax([grounding.box_iou(c["box"], gt) for c in choices]))
            result.update(box=choices[k]["box"], score=choices[k]["score"], user_choice=k, simulated=True)
    if keyframes is not None:
        result["keyframes"] = keyframes

    paths["run"].mkdir(parents=True, exist_ok=True)
    paths["boxes"].write_text(json.dumps(result, indent=2))
    record_timing(paths["timing"], {"ground": seconds}, len(frames))
    if result.get("multi"):
        note = f"{len(result['boxes'])} objects"
    elif result["box"]:
        note = f"box {result['box']} (score {result['score']:.2f})" + (" [asked user]" if result.get("ambiguous") else "")
    else:
        note = "no detection"
    print(f"  [ground] {clip}: '{text}' -> {note}")
    return result


def get_prompt(paths, click=None):
    if click:
        return prompts.click(*click)
    if paths["boxes"].exists():
        found = json.loads(paths["boxes"].read_text())
        if found.get("multi"):
            return {"frame": 0, "boxes": found["boxes"]}
        return prompts.box(*found["box"]) if found["box"] else None
    if paths["prompt"].exists() and "points" in (saved := json.loads(paths["prompt"].read_text())):
        points = saved["points"]
        return {"frame": 0, "points": points, "labels": [1] * len(points)}
    if paths["gt_masks"].exists():
        return prompts.auto_click(read_masks(paths["gt_masks"], 1)[0])
    raise ValueError(f"No prompt for {paths['run'].name}: pass --click X,Y or create {paths['prompt']}")


def record_timing(path, timing, n):
    data = json.loads(path.read_text()) if path.exists() else {}
    for stage, seconds in timing.items():
        data[stage] = {"seconds": round(seconds, 3), "frames": n, "sec_per_frame": round(seconds / n, 4)}
    path.write_text(json.dumps(data, indent=2))


def track(seg, frames, prompt_list):
    return sam2_tracker.track(frames, prompt_list, model=seg["model"],
                              offload_video_to_cpu=seg.get("offload_video_to_cpu", True),
                              image_size=seg.get("image_size"), click_mask=seg.get("click_mask", "best"))


def run_clip(cfg, clip, click=None, overwrite=False, video=True):
    paths = clip_paths(cfg, clip)
    if not paths["frames"].exists():
        raise FileNotFoundError(f"{paths['frames']} missing: run "
                                f"`python make_synthetic.py --config {cfg['_config_path']}`")
    frames = read_frames(paths["frames"], cfg["max_frames"])
    n = len(frames)
    paths["run"].mkdir(parents=True, exist_ok=True)
    timing = {}

    seg = cfg["segmentation"]
    if overwrite or not stage_done(paths["masks"], n):
        start = time.perf_counter()
        if seg["method"] == "oracle":
            masks = read_masks(paths["gt_masks"], n)
        else:
            prompt = get_prompt(paths, click)
            paths["used_prompt"].write_text(json.dumps(prompt, indent=2))
            if prompt is None:
                masks = [np.zeros(f.shape[:2], bool) for f in frames]
            else:
                masks = track(seg, frames, [prompt])
                keyframes = json.loads(paths["boxes"].read_text()).get("keyframes") if paths["boxes"].exists() else None
                if keyframes:
                    fixes = redetect.corrections(masks, keyframes, prompt.get("box"), **cfg["grounding"]["redetect"])
                    paths["used_prompt"].write_text(json.dumps({**prompt, "corrections": fixes}, indent=2))
                    if fixes:
                        print(f"  [track]  {clip}: re-detection corrects frames {[c['frame'] for c in fixes]}")
                        masks = track(seg, frames, [prompt] + fixes)
        timing["track"] = time.perf_counter() - start
        write_masks(paths["masks"], masks)
        print(f"  [track]  {clip}: {n} masks ({seg['method']})")
    else:
        masks = read_masks(paths["masks"], n)

    refined = refine.refine_all(masks, **(cfg.get("refine") or {}))
    write_masks(paths["masks_refined"], refined)

    settings = dict(cfg["fill"])
    method = settings.pop("method")
    if overwrite or not stage_done(paths["inpainted"], n):
        start = time.perf_counter()
        filled = filling.fill(frames, refined, method, **settings)
        timing["fill"] = time.perf_counter() - start
        write_frames(paths["inpainted"], filled)
        print(f"  [fill]   {clip}: {n} frames ({method})")
    else:
        filled = read_frames(paths["inpainted"], n)
        print(f"  [fill]   {clip}: already done, skipping")

    if timing:
        record_timing(paths["timing"], timing, n)

    if video:
        fps = cfg.get("video_fps", 12)
        write_video(paths["result_video"], filled, fps)
        write_video(paths["side_by_side"],
                    [np.hstack([overlay_mask(f, m), r]) for f, m, r in zip(frames, refined, filled)], fps)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--overlay", nargs="*", default=[], help="e.g. configs/overlays/fill_only.yaml")
    ap.add_argument("--clips", nargs="*", help="Subset of eval clips (default: all)")
    ap.add_argument("--video", help="Run on your own video instead of the benchmark")
    ap.add_argument("--name", help="Clip name for --video")
    ap.add_argument("--click", help="X,Y on the object in frame 0 (for --video)")
    ap.add_argument("--text", help='e.g. "remove the dog" (configs with grounding)')
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overlay)
    click = [int(v) for v in args.click.split(",")] if args.click else None

    if args.video:
        if not args.name or not (click or args.text):
            ap.error("--video needs --name and --click or --text")
        frames_dir = clip_paths(cfg, args.name)["frames"]
        if args.overwrite or not frames_dir.exists():
            frames = extract_video(args.video, cfg["max_frames"], cfg["max_height"])
            write_frames(frames_dir, frames)
            print(f"Extracted {len(frames)} frames to {frames_dir}")
        clips = [args.name]
    else:
        clips = args.clips or read_clip_list(cfg["eval_clips"])

    print(f"== {cfg['version']} on {len(clips)} clip(s) ==")
    if uses_grounding(cfg) and not click:
        for clip in clips:
            ground_clip(cfg, clip, text=args.text, overwrite=args.overwrite)
        grounding.unload()
    for clip in clips:
        run_clip(cfg, clip, click=click, overwrite=args.overwrite, video=not args.no_video)

    if not args.no_eval:
        import evaluate
        evaluate.run(cfg, clips)


if __name__ == "__main__":
    main()

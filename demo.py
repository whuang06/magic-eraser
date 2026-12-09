import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import gradio as gr

from masking_tracking import grounding
from run import clip_paths, extract_video, ground_clip, load_config, overlay_mask, read_frames, read_masks, \
    run_clip, write_frames

FILLS = {
    "Align frames + median, ours (I3b, fast)": "configs/I3b-tuned-2px.yaml",
    "Flow-guided, ours (I3a)": "configs/I3a-tuned.yaml",
    "ProPainter (I3d, best, slow)": "configs/I3d.yaml",
    "Telea (B0 baseline)": "configs/B0.yaml",
}
TEXT_CONFIG = "configs/I6.yaml"
CLICK_CONFIG = "configs/I7.yaml"
FAST_CONFIG = "configs/I5.yaml"


def demo_config(fill, use_text, fast):
    cfg = copy.deepcopy(load_config(FILLS[fill]))
    cfg["version"] = "demo"
    cfg["segmentation"] = load_config(TEXT_CONFIG if use_text else CLICK_CONFIG)["segmentation"]
    if fast:
        cfg["segmentation"]["image_size"] = load_config(FAST_CONFIG)["segmentation"]["image_size"]
    cfg.pop("grounding", None)
    if use_text:
        cfg["grounding"] = load_config(TEXT_CONFIG)["grounding"]
        cfg["grounding"]["disambiguate"]["simulate_user"] = False
        cfg["grounding"].pop("prompts_file", None)
    return cfg


def first_frame(name):
    return read_frames(clip_paths(load_config("configs/B0.yaml"), name)["frames"], 1)[0]


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_choices(name, choices, picked=None):
    img = first_frame(name)
    for i, c in enumerate(choices):
        x0, y0, x1, y1 = (int(v) for v in c["box"])
        color = (0, 220, 0) if i == picked else (0, 165, 255)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 3)
        cv2.rectangle(img, (x0, y0), (x0 + 30, y0 + 30), color, -1)
        cv2.putText(img, str(i + 1), (x0 + 8, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return rgb(img)


def on_upload(video):
    if not video:
        return None, None, None
    cfg = load_config("configs/B0.yaml")
    name = "demo_" + hashlib.md5(Path(video).read_bytes()).hexdigest()[:8]
    frames_dir = clip_paths(cfg, name)["frames"]
    if not frames_dir.exists():
        write_frames(frames_dir, extract_video(video, cfg["max_frames"], cfg["max_height"]))
    return rgb(first_frame(name)), name, None


def on_click(name, choices, evt: gr.SelectData):
    if not name:
        return None, None, None, ""
    x, y = evt.index
    if choices:
        inside = [i for i, c in enumerate(choices) if c["box"][0] <= x <= c["box"][2] and c["box"][1] <= y <= c["box"][3]]
        if not inside:
            return draw_choices(name, choices), None, None, "Click inside one of the numbered boxes."
        area = lambda i: (choices[i]["box"][2] - choices[i]["box"][0]) * (choices[i]["box"][3] - choices[i]["box"][1])
        k = min(inside, key=area)
        return draw_choices(name, choices, k), None, choices[k]["box"], f"Picked #{k + 1}. Press **Remove it**."
    img = first_frame(name)
    cv2.circle(img, (x, y), 8, (0, 255, 0), -1)
    cv2.circle(img, (x, y), 9, (255, 255, 255), 2)
    return rgb(img), [int(x), int(y)], None, ""


def run_removal(name, text, click, fill, fast, chosen):
    if not name:
        raise gr.Error("Upload a video first.")
    text = (text or "").strip()
    if not text and not click:
        raise gr.Error("Type what to remove, or click on it in the first frame.")
    cfg = demo_config(fill, bool(text), fast)
    paths = clip_paths(cfg, name)
    noun = grounding.clean_prompt(text).rstrip(".")

    if text and chosen:
        found = json.loads(paths["boxes"].read_text())
        found.update(box=chosen, user_choice=[c["box"] for c in found["choices"]].index(chosen))
        paths["boxes"].write_text(json.dumps(found, indent=2))
        note = f"Removing the {noun} you picked (#{found['user_choice'] + 1}). "
    else:
        shutil.rmtree(paths["run"], ignore_errors=True)
        note = ""
        if text:
            found = ground_clip(cfg, name, text=text, overwrite=True)
            grounding.unload()
            if found["box"] is None:
                raise gr.Error(f"Couldn't find '{text}' in the first frame. Try another word, or click on it.")
            if found.get("ambiguous"):
                msg = f"**{len(found['choices'])} things match '{text}'.** Click the one to remove, then press **Remove it**."
                return None, None, None, msg, draw_choices(name, found["choices"]), found["choices"], None
            note = (f"Found {len(found['boxes'])} × {noun}; removing all of them. " if found.get("multi")
                    else f"Found the {noun} (confidence {found['score']:.2f}). ")

    run_clip(cfg, name, click=None if text else click, overwrite=True)
    mask = read_masks(paths["masks"], 1)[0]
    note += f"Masked {100 * mask.mean():.1f}% of frame 0. Fill: {fill}."
    return (str(paths["result_video"]), str(paths["side_by_side"]), rgb(overlay_mask(first_frame(name), mask)),
            note, gr.update(), None, None)


def build_app():
    with gr.Blocks(title="Magic Eraser") as app:
        gr.Markdown("# Magic Eraser\nType what to remove (\"remove the dog\") **or** click on it in the first frame. "
                    "Clips are cut to 60 frames at 480p.")
        name, click, choices, chosen = gr.State(), gr.State(), gr.State(), gr.State()
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="1. Upload a video", sources=["upload"])
                first = gr.Image(label="2. ...or click the object (optional)", interactive=False)
                text = gr.Textbox(label="2. What to remove", placeholder="remove the dog")
                fill = gr.Radio(list(FILLS), value=list(FILLS)[0], label="3. Fill method")
                fast = gr.Checkbox(label="Fast tracking (I5: SAM 2 at 768 px)")
                go = gr.Button("Remove it", variant="primary")
            with gr.Column():
                result = gr.Video(label="Result")
                status = gr.Markdown()
                mask_view = gr.Image(label="What got selected (frame 0)")
                side = gr.Video(label="Input with mask | Result")

        reset = lambda: (None, None)
        video.change(on_upload, video, [first, name, click]).then(reset, None, [choices, chosen])
        text.change(reset, None, [choices, chosen])
        first.select(on_click, [name, choices], [first, click, chosen, status])
        go.click(run_removal, [name, text, click, fill, fast, chosen],
                 [result, side, mask_view, status, first, choices, chosen])
    return app


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args(argv)
    build_app().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

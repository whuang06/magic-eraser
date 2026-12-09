import gc
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

IRREGULAR_PLURALS = {"people", "men", "women", "children", "kids", "geese", "mice", "feet", "teeth"}
PREPOSITIONS = {"in", "on", "with", "at", "near", "by", "of", "from", "wearing", "holding", "behind"}


def clean_prompt(text):
    t = text.lower().strip()
    t = re.sub(r"^(please\s+)?(remove|erase|delete|get rid of)\s+", "", t)
    t = re.sub(r"^(the|a|an|all)\s+", "", t)
    return t.strip(" .!?") + "."


def read_prompts(path):
    prompts = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        # "name prompt" or "name davis_clip object_ids prompt" (real and multi-object clip lists)
        has_ids = len(parts) >= 4 and re.fullmatch(r"\d+(,\d+)*", parts[2])
        prompts[parts[0]] = " ".join(parts[3:] if has_ids else parts[1:])
    return prompts


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def load_model(name):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    device = _device()
    model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device).eval()
    return AutoProcessor.from_pretrained(name), model, device


@lru_cache(maxsize=1)
def load_clip(name):
    from transformers import CLIPModel, CLIPProcessor
    device = _device()
    return CLIPProcessor.from_pretrained(name), CLIPModel.from_pretrained(name).to(device).eval(), device


def unload():
    import torch
    load_model.cache_clear()
    load_clip.cache_clear()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect(img, text, model="IDEA-Research/grounding-dino-tiny", box_threshold=0.35, text_threshold=0.25):
    import torch
    from PIL import Image
    processor, net, device = load_model(model)
    image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    inputs = processor(images=image, text=clean_prompt(text), return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = net(**inputs)
    res = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold,
        target_sizes=[image.size[::-1]])[0]
    labels = res.get("text_labels", res["labels"])
    dets = [{"box": [round(float(v), 1) for v in b], "score": round(float(s), 4), "label": str(l)}
            for b, s, l in zip(res["boxes"].cpu(), res["scores"].cpu(), labels)]
    return sorted(dets, key=lambda d: -d["score"])


def rerank_clip(img, text, dets, model="openai/clip-vit-base-patch16"):
    """I2b: order by detector score x CLIP probability of each crop matching the whole prompt."""
    import torch
    from PIL import Image
    if len(dets) <= 1:
        return dets
    processor, net, device = load_clip(model)
    h, w = img.shape[:2]
    crops = []
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        px, py = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
        x0, y0 = max(0, int(x0 - px)), max(0, int(y0 - py))
        x1, y1 = min(w, int(x1 + px) + 1), min(h, int(y1 + py) + 1)
        crops.append(Image.fromarray(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)))
    caption = f"a photo of a {clean_prompt(text).rstrip('.')}"
    inputs = processor(text=[caption], images=crops, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        sims = net(**inputs).logits_per_image[:, 0].float().cpu().numpy()
    probs = np.exp(sims - sims.max())
    probs /= probs.sum()
    for d, s, p in zip(dets, sims, probs):
        d.update(clip=round(float(s), 3), clip_prob=round(float(p), 4), final=round(d["score"] * float(p), 4))
    return sorted(dets, key=lambda d: -d["final"])


def find(img, text, g):
    """Candidate boxes for the prompt, best first."""
    rr = g.get("rerank")
    threshold = rr.get("pool_threshold", 0.2) if rr else g["box_threshold"]
    dets = detect(img, text, model=g["model"], box_threshold=threshold, text_threshold=g["text_threshold"])
    if rr:
        dets = rerank_clip(img, text, dets[:rr.get("pool_size", 10)], rr.get("model", "openai/clip-vit-base-patch16"))
    return dets


def is_ambiguous(dets, ratio):
    """I2c: the runner-up scores within `ratio` of the best box."""
    return len(dets) > 1 and dets[1]["score"] >= ratio * dets[0]["score"]


def is_plural(text):
    """I6: 'all'/'both'/'every', or a plural head noun (the last word before the first preposition)."""
    words = re.findall(r"[a-z]+", text.lower())
    if {"all", "both", "every"} & set(words):
        return True
    head = []
    for w in words:
        if w in PREPOSITIONS:
            break
        if w not in {"remove", "erase", "delete", "please", "the", "a", "an"}:
            head.append(w)
    if not head:
        return False
    noun = head[-1]
    return noun in IRREGULAR_PLURALS or (noun.endswith("s") and not noun.endswith(("ss", "us", "is")))


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mask_to_box(mask):
    ys, xs = np.where(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def select_all(dets, min_score=0.45, nms_iou=0.5, max_objects=10):
    """I6: every box above min_score, dropping boxes that duplicate a better one."""
    kept = []
    for d in dets:
        if d["score"] >= min_score and len(kept) < max_objects \
                and all(box_iou(d["box"], k["box"]) <= nms_iou for k in kept):
            kept.append(d)
    return kept

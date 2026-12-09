import contextlib
import gc
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def largest_candidate(predictor, frame, prompt):
    """I7: of SAM's three masks for a click (part ... whole), keep the largest."""
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    image = SAM2ImagePredictor(predictor)
    image.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    candidates, _, _ = image.predict(point_coords=np.array(prompt["points"], dtype=np.float32),
                                     point_labels=np.array(prompt["labels"], dtype=np.int32),
                                     multimask_output=True)
    candidates = candidates > 0
    return candidates[int(np.argmax(candidates.sum(axis=(1, 2))))]


def add_prompt(predictor, state, frames, p, click_mask):
    if "boxes" in p:
        for obj_id, box in enumerate(p["boxes"], start=1):
            predictor.add_new_points_or_box(inference_state=state, frame_idx=p["frame"], obj_id=obj_id,
                                            box=np.array(box, dtype=np.float32))
    elif "box" in p:
        predictor.add_new_points_or_box(inference_state=state, frame_idx=p["frame"], obj_id=1,
                                        box=np.array(p["box"], dtype=np.float32))
    elif click_mask == "largest":
        predictor.add_new_mask(inference_state=state, frame_idx=p["frame"], obj_id=1,
                               mask=largest_candidate(predictor, frames[p["frame"]], p))
    else:
        predictor.add_new_points_or_box(inference_state=state, frame_idx=p["frame"], obj_id=1,
                                        points=np.array(p["points"], dtype=np.float32),
                                        labels=np.array(p["labels"], dtype=np.int32))


def track(frames, prompts, model="facebook/sam2.1-hiera-large", offload_video_to_cpu=True, image_size=None,
          click_mask="best"):
    """One boolean mask per frame: the union of every tracked object."""
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    device = _device()
    overrides = [f"++model.image_size={image_size}"] if image_size else []
    predictor = SAM2VideoPredictor.from_pretrained(model, device=device, hydra_overrides_extra=overrides)
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    h, w = frames[0].shape[:2]
    masks = [np.zeros((h, w), bool) for _ in frames]
    tmp = Path(tempfile.mkdtemp(prefix="sam2_frames_"))
    state = None
    try:
        for i, f in enumerate(frames):
            cv2.imwrite(str(tmp / f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with torch.inference_mode(), autocast:
            state = predictor.init_state(video_path=str(tmp), offload_video_to_cpu=offload_video_to_cpu)
            for p in prompts:
                add_prompt(predictor, state, frames, p, click_mask)
            for idx, _obj_ids, logits in predictor.propagate_in_video(state):
                masks[idx] = (logits > 0.0).any(dim=0).squeeze().cpu().numpy()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        predictor = state = None
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    return masks

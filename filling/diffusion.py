import gc
from functools import lru_cache

import cv2
import numpy as np

from filling import flow, homography
from filling.single_frame import fill_frame

PROPAGATE = {"flow": flow.propagate, "homography": homography.propagate}


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def load_pipeline(model, lcm):
    import torch
    from diffusers import LCMScheduler, StableDiffusionInpaintPipeline
    device = _device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    pipe = StableDiffusionInpaintPipeline.from_pretrained(model, torch_dtype=dtype, variant="fp16",
                                                          safety_checker=None, requires_safety_checker=False)
    if lcm:
        pipe.load_lora_weights(lcm, weight_name="pytorch_lora_weights.safetensors")
        pipe.fuse_lora()
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def unload():
    import torch
    load_pipeline.cache_clear()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def crop_box(mask, size):
    """Square window of side `size` (at most the frame) centred on the mask, inside the frame."""
    h, w = mask.shape
    side = min(size, h, w)
    ys, xs = np.nonzero(mask)
    side = max(side, min(max(np.ptp(ys), np.ptp(xs)) + 1, h, w))
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    return y0, x0, side


def generate(pipe, img, mask, prompt, negative, strength, steps, guidance, seed, mask_shape, size=512):
    import torch
    from PIL import Image
    y0, x0, side = crop_box(mask, size)
    crop = cv2.cvtColor(img[y0:y0 + side, x0:x0 + side], cv2.COLOR_BGR2RGB)
    m = mask[y0:y0 + side, x0:x0 + side].astype(np.uint8) * 255
    shown = m
    if mask_shape == "box":
        # a hole shaped like the object invites the model to draw an object; a box hides the shape
        ys, xs = np.nonzero(m)
        shown = np.zeros_like(m)
        shown[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 255
    result = pipe(prompt=prompt, negative_prompt=negative or None,
                  image=Image.fromarray(crop).resize((size, size), Image.BICUBIC),
                  mask_image=Image.fromarray(shown).resize((size, size), Image.NEAREST),
                  strength=strength, num_inference_steps=steps, guidance_scale=guidance,
                  generator=torch.Generator().manual_seed(seed)).images[0]
    out = img.copy()
    gen = cv2.cvtColor(np.array(result.resize((side, side), Image.BICUBIC)), cv2.COLOR_RGB2BGR)
    region = out[y0:y0 + side, x0:x0 + side]
    region[m > 0] = gen[m > 0]
    return out


def fill(frames, masks, propagation=None, prompt="background", negative="", strength=0.6, steps=6,
         guidance=1.0, seed=0, mask_grow=4, mask_shape="exact", temporal=True, radius=5, algorithm="telea",
         model="stable-diffusion-v1-5/stable-diffusion-inpainting", lcm="latent-consistency/lcm-lora-sdv1-5"):
    """I3c: propagate, then SDEdit only the never-seen pixels, starting from the previous result carried along the flow."""
    settings = dict(propagation or {"method": "homography"})
    props = PROPAGATE[settings.pop("method")](frames, masks, **settings)
    pipe = None
    out = []
    for t, (img, unknown) in enumerate(props):
        if not unknown.any():
            out.append(img)
            continue
        start = fill_frame(img, unknown, radius, algorithm)
        if temporal and t > 0:
            back = flow.complete_flow(flow.compute_flow(frames[t], frames[t - 1], flow.FARNEBACK), masks[t], 15)
            carried = flow.sample(out[t - 1], back, cv2.INTER_LINEAR)
            start[unknown] = carried[unknown]
        if strength <= 0:
            out.append(start)
            continue
        pipe = pipe or load_pipeline(model, lcm)
        region = homography.dilate(unknown, mask_grow) & masks[t] if mask_grow else unknown
        out.append(generate(pipe, start, region, prompt, negative, strength, steps, guidance, seed, mask_shape))
    return out

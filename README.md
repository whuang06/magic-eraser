# Magic Eraser: Text-Driven Object Removal in Video

CIS 5810 Final Project, Fall 2026 (Group 35: Daniel Zhang, William Huang).

Give a short video and a prompt ("remove the dog", or a click). The pipeline finds the object with Grounding DINO, tracks it with SAM 2 and fills the background. Each iteration in the final report has a config in `configs/`.

## Pipeline

| Stage | Code | Iterations |
|---|---|---|
| Grounding: text → box on frame 0 | `masking_tracking/grounding.py` | I2, I2b (CLIP re-rank), I2c (ask when unsure), I6 (plural prompts) |
| Tracking: box or click → mask per frame | `masking_tracking/sam2_tracker.py`, `redetect.py` | B0, I4 (re-detection), I5 (speed), I7 (whole-object click) |
| Mask refinement | `masking_tracking/refine.py` | I1 |
| Fill | `filling/` | B0 `single_frame`, I3a `flow`, I3b `homography`, I3c `diffusion`, I3d `propainter`, I3e `diffueraser` |
| Evaluation | `evaluate.py`, `metrics_deep.py` | J&F, grounding hits, objects found, LPIPS / PSNR mask, SSIM, RAFT flicker, s/frame |

`run.py` runs all stages for one config, writes `runs/<version>/<clip>/` and scores each clip into `results/`.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

git clone https://github.com/sczhou/ProPainter.git third_party/ProPainter
python3.12 -m venv .venv-propainter
.venv-propainter/bin/pip install -r requirements-propainter.txt
mkdir -p weights
for f in ProPainter.pth recurrent_flow_completion.pth raft-things.pth; do
  curl -L -o weights/$f https://github.com/sczhou/ProPainter/releases/download/v0.1.0/$f
done

bash scripts/setup_diffueraser.sh                # optional, I3e only

curl -LO https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
unzip DAVIS-2017-trainval-480p.zip && rm DAVIS-2017-trainval-480p.zip
```

Other weights download from Hugging Face on first use. On a Mac, set `PYTORCH_ENABLE_MPS_FALLBACK=1`. Install `ffmpeg` so result videos play in a browser.

## Usage

```bash
python demo.py                                   # Gradio app at http://127.0.0.1:7860
python run.py --config configs/I3b-tuned-2px.yaml --video my.mp4 --name my_clip --text "remove the dog"
python run.py --config configs/I3d.yaml --video my.mp4 --name my_clip --click 320,240
python run.py --config configs/B0.yaml --overlay configs/overlays/real_test.yaml   # a config on a test set
bash scripts/reproduce.sh                        # every iteration in the report (or: data fill grounding tracking)
```

Test sets are built from DAVIS by `make_synthetic.py` (pasted objects with a known clean background: `eval_clips.txt`, dev `dev_clips.txt`) and `make_real.py` (unedited videos: `real_clips.txt`, `real_dev_clips.txt`, `multi_clips.txt`, `multi_dev_clips.txt`). Overlays in `configs/overlays/` switch a config to another set. Settings are tuned on dev sets with `sweep.py` (fills, refinement) and `eval_grounding.py` (grounding).

| Config | Iteration |
|---|---|
| `B0` | baseline: click, SAM 2, Telea |
| `I1`, `I1-tuned` | mask refinement |
| `I2`, `I2b`, `I2c` | text prompt; CLIP re-rank; ask when unsure |
| `B0-tuned`, `I1-tuned`, `I3a-tuned` | T: tuning on the expanded dev set |
| `I3a`, `I3a-tuned` | flow-guided propagation |
| `I3b`, `I3b-tuned`, `I3b-tuned-2px` | homography + temporal median (+ 2 px mask margin) |
| `I3c`, `I3c-tuned`, `I3c-tuned-2px` | propagation + Stable Diffusion for unseen pixels |
| `I3d`, `I3e` | ProPainter, DiffuEraser |
| `I3b-agree` | nearest frame where aligned frames disagree |
| `I4`, `I4b` | re-detection every 10 frames |
| `I5`, `I5-512` | SAM 2 at 768 px / 512 px |
| `I6` | plural prompts keep every match |
| `I7` | click keeps SAM 2's largest mask |

## Attribution

SAM 2 (Apache 2.0); Grounding DINO and CLIP via Hugging Face Transformers; ProPainter (S-Lab License 1.0, non-commercial) and DiffuEraser, run unmodified from `third_party/`; Stable Diffusion 1.5 inpainting and LCM-LoRA via Diffusers; LPIPS; RAFT via torchvision; OpenCV; DAVIS 2017; Gradio.

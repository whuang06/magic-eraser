#!/bin/bash
# Reruns every iteration in the final report in order. Run from the repo root:
#   bash scripts/reproduce.sh [data] [fill] [grounding] [tracking]   (default: all)
# Sweeps rewrite configs/*-tuned.yaml with the best.
set -e
cd "$(dirname "$0")/.."
PY=".venv/bin/python -u"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} PYTORCH_ENABLE_MPS_FALLBACK=1
SECTIONS=${*:-data fill grounding tracking}
want() { [[ " $SECTIONS " == *" $1 "* ]]; }
run() { $PY run.py --no-video --config "configs/$1.yaml" "${@:2}"; }
REAL="--overlay configs/overlays/real_test.yaml"
REAL_DEV="--overlay configs/overlays/real_dev.yaml"
MULTI="--overlay configs/overlays/multi_test.yaml"
MULTI_DEV="--overlay configs/overlays/multi_dev.yaml"

if want data; then
  $PY make_synthetic.py --config configs/B0.yaml
  $PY make_synthetic.py --config configs/B0.yaml --clips-file configs/dev_clips.txt
  for list in real_clips real_dev_clips multi_clips multi_dev_clips; do
    $PY make_real.py --config configs/B0.yaml --clips-file configs/$list.txt
  done
fi

if want fill; then
  run B0
  run B0 $REAL
  run B0 $REAL_DEV
  # T: single-frame fills (B0-tuned), mask refinement (I1-tuned), flow propagation (I3a-tuned)
  $PY sweep.py --config configs/B0.yaml --name B0-radius-algo \
    --param fill.radius 1 3 5 7 9 11 15 --param fill.algorithm telea ns
  $PY sweep.py --config configs/B0.yaml --name B0-xphoto --param fill.algorithm fsr_fast shiftmap
  $PY sweep.py --config configs/I1.yaml --overlay configs/overlays/fill_b0_tuned.yaml --name I1-coord \
    --masks sam2 --search coord --rounds 2 --reference configs/B0-tuned.yaml --save-best configs/I1-tuned.yaml \
    --param refine.min_blob_area 0 50 100 400 --param refine.fill_holes true false \
    --param refine.dilate_px 0 1 2 3 5 8
  $PY sweep.py --config configs/I3a.yaml --name I3a-coord --search coord --rounds 2 \
    --reference configs/B0-tuned.yaml --save-best configs/I3a-tuned.yaml \
    --param fill.max_hops 1 2 3 5 8 12 none --param fill.flow_dilate_px 5 10 15 25 \
    --param fill.algorithm telea ns --param fill.radius 3 5 9 15 --param fill.winsize 9 15 25 35 \
    --param fill.levels 3 5 --param fill.iterations 3 5 --param fill.poly_n 5 7 \
    --param fill.poly_sigma 1.1 1.2 1.5 --param fill.pyr_scale 0.5 0.7
  # I3b: homography + median, tuned on true masks, then its mask margin on SAM 2 masks (I3b-tuned-2px)
  $PY sweep.py --config configs/I3b.yaml --name I3b-coord --search coord --rounds 2 \
    --reference configs/B0-tuned.yaml --save-best configs/I3b-tuned.yaml \
    --param fill.reduce median nearest --param fill.window 3 5 10 20 none --param fill.features_kind orb sift \
    --param fill.n_features 1000 2000 4000 --param fill.ratio 0.7 0.75 0.8 --param fill.ransac_thresh 1 2 3 5 \
    --param fill.min_inliers 15 30 60 --param fill.mask_margin 0 5 10 20 --param fill.algorithm telea ns \
    --param fill.radius 3 5 15
  $PY sweep.py --config configs/I3b-tuned.yaml --name I3b-refine --masks sam2 --param refine.dilate_px 0 1 2 3 5
  # I3c: diffusion for unseen pixels, tuned on the first 24 frames of each dev clip
  prop() { $PY -c "import yaml,sys; f=yaml.safe_load(open(sys.argv[1]))['fill']; [f.pop(k) for k in ('radius','algorithm')]; print(yaml.safe_dump(f, default_flow_style=True, width=1000).strip())" "$1"; }
  $PY sweep.py --config configs/I3c.yaml --overlay configs/overlays/first_24_frames.yaml --name I3c-coord \
    --search coord --rounds 1 --reference configs/B0-tuned.yaml --save-best configs/I3c-tuned.yaml \
    --param fill.propagation "$(prop configs/I3a-tuned.yaml)" "$(prop configs/I3b-tuned.yaml)" \
    --param fill.strength 0 0.4 0.6 0.8 1.0 --param fill.steps 4 6 8 --param fill.temporal true false \
    --param fill.mask_grow 0 4 8
  sed -i.bak 's/^max_frames: 24$/max_frames: 60/' configs/I3c-tuned.yaml && rm configs/I3c-tuned.yaml.bak
  # I3b-agree: nearest frame where the aligned frames disagree (rejected on dev)
  $PY sweep.py --config configs/I3b-agree.yaml --name I3b-agree --reference configs/I3b-tuned-2px.yaml \
    --param fill.agree none 5 10 15 20 30 45
  for v in B0-tuned I1 I1-tuned I3a I3a-tuned I3b I3b-tuned I3b-tuned-2px I3c I3c-tuned I3c-tuned-2px I3d; do
    run $v
  done
  run I3e --clips dog_on_soapbox   # needs bash scripts/setup_diffueraser.sh; ~76 s/frame
fi

if want grounding; then
  $PY eval_grounding.py --configs configs/I2.yaml configs/I2b.yaml configs/I2c.yaml
  $PY eval_grounding.py --configs configs/I6.yaml --clips-file configs/multi_dev_clips.txt \
    --multi-min-scores 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.7 --out results/multi_grounding_dev.csv
  for v in I2 I2b I2c; do run $v; run $v $REAL; done
  run I2c $REAL_DEV
  for v in I2c I6; do run $v $MULTI_DEV; run $v $MULTI; done
fi

if want tracking; then
  for v in I4 I4b; do run $v $REAL_DEV; done
  run I4 $REAL
  run I7 $REAL_DEV
  run I7 $REAL
  run I7
  for v in I5 I5-512; do run $v $REAL_DEV; done
  run I5 $REAL
  run I5
fi

"""Predict PNG label maps with a checkpoint from nnUNetTrainerV2 (or Partial).
   python 03_predict.py --plans <plans.json> --ckpt <checkpoint> --in_dir <png dir> --out_dir <dir> [--cases cases.json]
   --cases : json list of case ids to keep (e.g. the validation keys of fold 0)."""
import argparse, json, os
import cv2, torch
from infer_common import load_model, list_images, probs_batches

ap = argparse.ArgumentParser()
for a in ("plans", "ckpt", "in_dir", "out_dir"):
    ap.add_argument("--" + a, required=True)
ap.add_argument("--cases"); ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out_dir, exist_ok=True)
net, norm, n_cls = load_model(a.plans, a.ckpt, dev)
files, names = list_images(a.in_dir, json.load(open(a.cases)) if a.cases else None)
name_of = dict(zip(files, names))
for fb, p in probs_batches(net, norm, files, dev, a.bs):
    for f, lab in zip(fb, p.argmax(1).numpy().astype("uint8")):
        cv2.imwrite(os.path.join(a.out_dir, name_of[f] + ".png"), lab)
print(f"{len(files)} predictions -> {a.out_dir} ({n_cls} classes)")

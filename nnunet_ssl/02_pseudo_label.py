"""
Stage B - positive-only pseudo labels on the unlabelled train slices and the test slices.
Adds cases 'pseudo_tr<i>' / 'pseudo_te<i>' to the nnU-Net raw dataset + pos_labels.json (trusted classes per case).
Only classes that the model segments well on validation (per-class Dice >= --gate) and pixels with p >= --tau are kept.
Afterwards run:  nnUNetv2_preprocess -d 501 -plans_name nnUNetResEncUNetMPlans -c 2d -np 4
"""
import argparse, glob, json, os, shutil
import cv2, numpy as np, torch
from infer_common import load_model, probs_batches

ap = argparse.ArgumentParser()
for a in ("plans", "ckpt", "raw_dir", "train_dir", "test_dir"):
    ap.add_argument("--" + a, required=True)
ap.add_argument("--gate_json"); ap.add_argument("--gate", type=float, default=0.5)
ap.add_argument("--tau", type=float, default=0.9); ap.add_argument("--min_px", type=int, default=20)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
net, norm, n_cls = load_model(a.plans, a.ckpt, dev)
labelled = {int(k.split("_")[1]) for k in json.load(open(f"{a.raw_dir}/annotated_labels.json"))}
gate = np.ones(n_cls, bool)
if a.gate_json:
    d = json.load(open(a.gate_json)); gate[:] = False
    for c, v in d.items():
        gate[int(c)] = v >= a.gate
gate[0] = False
print("classes used for pseudo labels:", np.where(gate)[0].tolist())

jobs = [(f"pseudo_tr{i}", f"{a.train_dir}/{i}.png") for i in range(len(glob.glob(f"{a.train_dir}/*.png"))) if i not in labelled]
jobs += [(f"pseudo_te{i}", f"{a.test_dir}/{i}.png") for i in range(len(glob.glob(f"{a.test_dir}/*.png")))]
pos = {}
os.makedirs(f"{a.raw_dir}/imagesTr", exist_ok=True)
cid_of = {src: cid for cid, src in jobs}
for fb, probs in probs_batches(net, norm, [s for _, s in jobs], dev, 16):
    for src, p in zip(fb, probs):
        cid = cid_of[src]
        conf, arg = p.float().max(0)
        lab = torch.where((conf >= a.tau) & torch.from_numpy(gate)[arg], arg, torch.zeros_like(arg)).numpy().astype(np.uint8)
        cnt = np.bincount(lab.ravel(), minlength=n_cls)
        keep = [c for c in range(1, n_cls) if cnt[c] >= a.min_px]
        lab[~np.isin(lab, keep)] = 0
        if not keep:
            continue
        shutil.copy(src, f"{a.raw_dir}/imagesTr/{cid}_0000.png")
        cv2.imwrite(f"{a.raw_dir}/labelsTr/{cid}.png", lab)
        pos[cid] = keep
old = json.load(open(f"{a.raw_dir}/pos_labels.json")) if os.path.isfile(f"{a.raw_dir}/pos_labels.json") else {}
old.update(pos); json.dump(old, open(f"{a.raw_dir}/pos_labels.json", "w"))
hist = np.bincount([c for v in pos.values() for c in v], minlength=n_cls)
print(f"{len(pos)}/{len(jobs)} slices got pseudo labels; slices per class:", {c: int(hist[c]) for c in range(1, n_cls) if hist[c]})

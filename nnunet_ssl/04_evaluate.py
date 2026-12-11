"""
Challenge-style metric: Dice per organ, averaged over organs of each image, then over images.
--annotated_only (validation): organs restricted to annotated_labels.json classes of each slice
(the real test has ALL organs annotated, so expect a lower number than on the partial val: 0.77 val -> 0.59 test in 2025).

  python 04_evaluate.py --pred_dir <nnUNet predictions (png)> --gt_dir $nnUNet_raw/Dataset501_RaidiumCT/labelsTr \
        --ann_json $nnUNet_raw/Dataset501_RaidiumCT/annotated_labels.json
"""
import argparse, glob, json, os, collections
import cv2, numpy as np


def image_dice(pred, gt, classes):
    ds = []
    for c in classes:
        g, p = gt == c, pred == c
        if g.sum() == 0:                       # annotated-but-absent: only a false positive hurts (convention: skip)
            continue
        ds.append(2 * (g & p).sum() / (g.sum() + p.sum()))
    return np.mean(ds) if ds else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True); ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--ann_json"); ap.add_argument("--annotated_only", action="store_true", default=True)
    ap.add_argument("--per_class_json", help="write per-class mean Dice here"); ap.add_argument("--pairs", help="pairs.json from 00b")
    a = ap.parse_args()
    ann = json.load(open(a.ann_json)) if a.ann_json else {}
    scores, pc, conf = [], collections.defaultdict(list), np.zeros((64, 64), np.int64)
    for f in sorted(glob.glob(os.path.join(a.pred_dir, "*.png"))):
        cid = os.path.basename(f)[:-4]
        g = os.path.join(a.gt_dir, cid + ".png")
        if not os.path.exists(g):
            continue
        pred, gt = cv2.imread(f, 0), cv2.imread(g, 0)
        cls = ann.get(cid, []) if a.annotated_only and ann else [c for c in np.unique(gt) if c > 0]
        d = image_dice(pred, gt, cls)
        if d is not None:
            scores.append(d)
        for c in cls:
            if (gt == c).any():
                pc[int(c)].append(2 * ((gt == c) & (pred == c)).sum() / ((gt == c).sum() + (pred == c).sum()))
                conf[c] += np.bincount(pred[gt == c], minlength=64)[:64]
    print(f"{len(scores)} images  mean Dice = {np.mean(scores):.4f}")
    cm = {c: float(np.mean(v)) for c, v in pc.items()}
    print(f"class-balanced mean Dice (mean over {len(cm)} classes) = {np.mean(list(cm.values())):.4f}")
    print("weakest classes (class: dice, n slices):", [(c, round(d, 2), len(pc[c])) for c, d in sorted(cm.items(), key=lambda t: t[1])[:12]])
    if a.per_class_json:
        json.dump(cm, open(a.per_class_json, "w"))
    if a.pairs:
        for x, y in json.load(open(a.pairs)):
            fx, fy = conf[x, y] / max(1, conf[x].sum()), conf[y, x] / max(1, conf[y].sum())
            print(f"pair {x}<->{y}: {x}->{y} {fx:.1%} | {y}->{x} {fy:.1%}  (swap rate)")


if __name__ == "__main__":
    main()

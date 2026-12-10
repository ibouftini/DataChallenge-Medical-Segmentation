"""
Challenge-style metric: Dice per organ, averaged over organs of each image, then over images.
--annotated_only (validation): organs restricted to annotated_labels.json classes of each slice
(the real test has ALL organs annotated, so expect a lower number than on the partial val: 0.77 val -> 0.59 test in 2025).

  python 04_evaluate.py --pred_dir <nnUNet predictions (png)> --gt_dir $nnUNet_raw/Dataset501_RaidiumCT/labelsTr \
        --ann_json $nnUNet_raw/Dataset501_RaidiumCT/annotated_labels.json
"""
import argparse, glob, json, os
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
    a = ap.parse_args()
    ann = json.load(open(a.ann_json)) if a.ann_json else {}
    scores = []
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
    print(f"{len(scores)} images  mean Dice = {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()

"""Tiny fake dataset in the challenge layout, only to smoke-test the pipeline on CPU."""
import json, os, sys
import cv2, numpy as np, pandas as pd
out = sys.argv[1]; rng = np.random.default_rng(0)
N, NL, NT, K = 60, 40, 12, 6
for d in ("train-images", "test-images"): os.makedirs(f"{out}/{d}", exist_ok=True)
Y = np.zeros((N, 256, 256), np.uint8); ann = []
def draw():
    img = np.full((256, 256), 40, np.uint8); lab = np.zeros((256, 256), np.uint8)
    for c in range(1, K + 1):
        cx, cy = 40 + 30 * c, 60 + 20 * (c % 3) * 3 + rng.integers(-5, 5)
        cv2.ellipse(img, (int(cx), int(cy)), (14 + c, 10 + c), 0, 0, 360, 60 + 25 * c, -1)
        cv2.ellipse(lab, (int(cx), int(cy)), (14 + c, 10 + c), 0, 0, 360, c, -1)
    return cv2.GaussianBlur(img, (5, 5), 0) + rng.integers(0, 6, (256, 256), dtype=np.uint8), lab
for i in range(N):
    img, lab = draw(); cv2.imwrite(f"{out}/train-images/{i}.png", img)
    if i < NL:
        A = sorted(rng.choice(np.arange(1, K + 1), rng.integers(2, K + 1), replace=False).tolist())
        lab[~np.isin(lab, A)] = 0; Y[i] = lab; ann.append(A)
    else: ann.append([])
for i in range(NT):
    cv2.imwrite(f"{out}/test-images/{i}.png", draw()[0])
pd.DataFrame(Y.reshape(N, -1).T).to_csv(f"{out}/y_train.csv")
json.dump(ann, open(f"{out}/annotated_labels.json", "w"))

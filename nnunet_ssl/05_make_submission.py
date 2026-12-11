"""
Turn nnU-Net prediction PNGs (case_XXXX.png from nnUNetv2_predict on imagesTs) into the challenge CSV.
Format copied from the 2025 pipeline: rows = 65536 pixels ("Pixel i"), columns = "<idx>.png", values uint8.
(Check the header/index against the sample y_test file from the challenge 'supplementary files' before submitting.)
"""
import argparse, glob, os
import cv2, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--pred_dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--expect", type=int, default=500, help="number of test images the platform expects")
a = ap.parse_args()
fs = sorted(glob.glob(os.path.join(a.pred_dir, "case_*.png")), key=lambda f: int(os.path.basename(f)[5:-4]))
idx = [int(os.path.basename(f)[5:-4]) for f in fs]
data = np.stack([cv2.imread(f, 0).flatten() for f in fs], 1).astype(np.uint8)
assert data.shape[0] == 65536, data.shape
assert idx == list(range(a.expect)), f"expected images 0..{a.expect-1} in order, got {len(idx)} (missing: {sorted(set(range(a.expect))-set(idx))[:10]})"
print("label range:", data.min(), "-", data.max(), "| distinct labels:", len(np.unique(data)))
pd.DataFrame(data, columns=[f"{i}.png" for i in idx], index=[f"Pixel {i}" for i in range(65536)]).to_csv(a.out)
print(f"{len(idx)} images -> {a.out}")

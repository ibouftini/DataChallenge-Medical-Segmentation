"""Find left/right pairs from the labels: mirrored centroids about the body midline, same height, similar size, co-occurring.
   python 00b_mine_pairs.py --labels_dir $nnUNet_raw/Dataset501_RaidiumCT/labelsTr --out pairs.json"""
import argparse, glob, json
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--labels_dir", required=True); ap.add_argument("--out", default="pairs.json")
a = ap.parse_args()
fs = sorted(glob.glob(f"{a.labels_dir}/case_*.png"))
st = {}
pres = np.zeros((len(fs), 64), bool)
for i, f in enumerate(fs):
    y = cv2.imread(f, 0)
    for c in np.unique(y):
        if c == 0: continue
        yy, xx = np.nonzero(y == c)
        st.setdefault(int(c), []).append((xx.mean(), yy.mean(), len(xx))); pres[i, c] = True
S = {c: (np.mean([t[0] for t in v]), np.mean([t[1] for t in v]), np.median([t[2] for t in v]), len(v)) for c, v in st.items()}
print("cls | n | mean x | mean y | median area")
for c in sorted(S): print(f"{c:3d} | {S[c][3]:3d} | {S[c][0]:6.1f} | {S[c][1]:6.1f} | {S[c][2]:7.0f}")
cand = []
for x in S:
    for y in S:
        if x >= y or S[x][3] < 8 or S[y][3] < 8: continue
        mirror = abs((S[x][0] - 128) + (S[y][0] - 128)); dy = abs(S[x][1] - S[y][1]); ar = S[x][2] / S[y][2]
        co = (pres[:, x] & pres[:, y]).sum() / max(1, (pres[:, x] | pres[:, y]).sum())
        if mirror <= 15 and dy <= 15 and 0.5 <= ar <= 2 and co >= 0.4 and abs(S[x][0] - S[y][0]) > 20:
            cand.append((mirror + dy, x, y, co))
cand.sort()
print("\nleft/right pair candidates (class a, class b, mirror+dy error px, co-occurrence):")
for e, x, y, co in cand: print(f"  {x:2d} {y:2d}  err {e:5.1f}  co {co:.2f}")
json.dump([[x, y] for _, x, y, _ in cand], open(a.out, "w"))

"""
Step 0 - convert the challenge data to nnU-Net v2 raw format.

Expected input (same layout as the 2025 repo):
    <data_dir>/train-images/{0..1999}.png
    <data_dir>/test-images/{0..499}.png
    <data_dir>/y_train.csv            (rows = 65536 pixels, cols = images)
    <data_dir>/annotated_labels.json  (list, one list of annotated class ids per labelled image)

Output (under $nnUNet_raw):
    Dataset<ID>_RaidiumCT/{imagesTr,labelsTr,dataset.json,annotated_labels.json}
and, under --work_dir:
    imagesTs/case_XXXX_0000.png   (test images, for nnUNetv2_predict)
    all_images/*.png              (every train+test image: SSL pool, no labels used)

Only the 800 annotated slices become nnU-Net training cases. The 1200 unlabelled
train slices + 500 test slices are used by the SSL pre-training (01_ssl_pretrain.py).
"""
import argparse, json, os, shutil
import cv2, numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--dataset_id", type=int, default=501)
    a = ap.parse_args()

    raw = os.environ.get("nnUNet_raw")
    if not raw:
        raise SystemExit("export nnUNet_raw / nnUNet_preprocessed / nnUNet_results first")
    ds = os.path.join(raw, f"Dataset{a.dataset_id:03d}_RaidiumCT")
    for d in ("imagesTr", "labelsTr"):
        os.makedirs(os.path.join(ds, d), exist_ok=True)
    os.makedirs(os.path.join(a.work_dir, "imagesTs"), exist_ok=True)
    os.makedirs(os.path.join(a.work_dir, "all_images"), exist_ok=True)

    print("reading y_train.csv ...")
    y = pd.read_csv(os.path.join(a.data_dir, "y_train.csv"), index_col=0).T.values.reshape(-1, 256, 256)
    ann = json.load(open(os.path.join(a.data_dir, "annotated_labels.json")))
    print(f"labels: {y.shape}, annotated.json entries: {len(ann)}")

    labelled = [i for i in range(len(y)) if len(ann[i]) > 0 or y[i].any()] if len(ann) >= len(y) \
        else list(range(len(ann)))
    print(f"labelled slices: {len(labelled)} (expected 800)")
    n_cls = int(max(y.max(), max((max(l) for l in ann if l), default=0)))
    print(f"max class id: {n_cls}")

    ann_out, stats = {}, dict(px_unlisted=0, px_fg=0, empty_mask=0)
    for i in labelled:
        cid = f"case_{i:04d}"
        img = cv2.imread(os.path.join(a.data_dir, "train-images", f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(os.path.join(ds, "imagesTr", f"{cid}_0000.png"), img)
        lab = y[i].astype(np.uint8)
        cv2.imwrite(os.path.join(ds, "labelsTr", f"{cid}.png"), lab)
        ann_out[cid] = sorted(int(c) for c in ann[i])
        fg = lab > 0
        stats["px_fg"] += int(fg.sum())
        stats["px_unlisted"] += int((fg & ~np.isin(lab, ann_out[cid])).sum())
        stats["empty_mask"] += int(not fg.any())
    print("label sanity:", stats,
          "-> px_unlisted>0 means masks contain classes absent from annotated_labels.json (they get IGNORED by the loss)")
    json.dump(ann_out, open(os.path.join(ds, "annotated_labels.json"), "w"))

    json.dump({
        "channel_names": {"0": "CT"},           # CTNormalization: global clip + z-score (keeps the fixed window)
        "labels": {"background": 0, **{f"s{c}": c for c in range(1, n_cls + 1)}},
        "numTraining": len(labelled),
        "file_ending": ".png",
    }, open(os.path.join(ds, "dataset.json"), "w"), indent=2)

    for i in range(len(y)):
        shutil.copy(os.path.join(a.data_dir, "train-images", f"{i}.png"), os.path.join(a.work_dir, "all_images", f"train_{i}.png"))
    for f in sorted(os.listdir(os.path.join(a.data_dir, "test-images"))):
        if not f.endswith(".png"):
            continue
        i = int(f[:-4])
        shutil.copy(os.path.join(a.data_dir, "test-images", f), os.path.join(a.work_dir, "imagesTs", f"case_{i:04d}_0000.png"))
        shutil.copy(os.path.join(a.data_dir, "test-images", f), os.path.join(a.work_dir, "all_images", f"test_{i}.png"))
    print("done ->", ds)


if __name__ == "__main__":
    main()

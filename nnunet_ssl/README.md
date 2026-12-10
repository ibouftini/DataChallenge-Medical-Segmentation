# 2026 attempt: nnU-Net ResEnc (2D) + masked-image-modelling pre-training + partial-label loss

2025 result to beat: **59 Dice (test)** — 4-model ImageNet-pretrained smp ensemble. Organisers' plain nnU-Net: 43.99.
=> "plain nnU-Net" alone is *not* expected to beat us; the gain has to come from the three items below.

## Decisions (and why)

| Question | Decision | Reason |
|---|---|---|
| Primus vs ResUNet | **nnU-Net ResEnc-M, 2D.** Primus dropped. | `dynamic_network_architectures` Primus is 3-D only (`assert len(input_shape)==3`), and a ViT from scratch on 800 slices is a poor bet. |
| SSL method | **Masked reconstruction (MAE/SparK-style) of the full U-Net**, mask 60 % of 16x16 patches, L1+L2 on masked pixels, on all 2500 slices (train+test, no labels). | Dense objective pre-trains the decoder too; instance-discrimination (MoCo/SimCLR) is weak on near-identical CT slices and needs big batches/negatives; nnssl (Wald 2025) found MAE the most reliable for ResEnc U-Nets. Net is **identical** to the fine-tuned one (built from plans.json) so every tensor but the seg heads transfers. |
| Partial labels | **Marginal CE + Dice** (`trainers/nnUNetTrainerPartial.py`) | bg pixels may hide non-annotated organs: loss = -log(P(bg)+Σ_{c∉A}P(c)); Dice only on annotated classes; masked pixels of unlisted classes ignored. 2025 code treated every 0 as true background. |
| Augmentation | no flips, rot ±15° (nnU-Net default is ±180° + mirror) | left/right organs are different classes and absolute position is informative. |
| Normalisation | `CT` scheme (global clip + z-score from fingerprint) | keeps the fixed window; per-image z-score would not. |

## Rules check
* Self-supervised pre-training on the provided train+test images is allowed. **Do NOT use nnssl / OpenMind / RadImageNet weights** — they are radiological pre-training and forbidden.
* ⚠ The old `train.py`/`predict.py` at repo root load `radimagenet_weights` (and import a `segmentation/` package that is not in the repo). Do not reuse them for submission.

## Runbook (GPU needed; Kaggle T4/P100 or better)
```bash
pip install nnunetv2 opencv-python-headless pandas
export nnUNet_raw=$PWD/nn/raw nnUNet_preprocessed=$PWD/nn/pre nnUNet_results=$PWD/nn/res
./install_trainer.sh

python 00_prepare_data.py --data_dir data/raw --work_dir work          # check "label sanity" + 800 labelled
nnUNetv2_plan_and_preprocess -d 501 -pl nnUNetPlannerResEncM -c 2d --verify_dataset_integrity

# SSL (≈105M-param net; start with 100 epochs and look at recon_ep*.png)
python 01_ssl_pretrain.py --plans $nnUNet_preprocessed/Dataset501_RaidiumCT/nnUNetResEncUNetMPlans.json \
       --pool work/all_images --out ssl --epochs 400 --bs 32

# A/B on fold 0: scratch vs SSL init (same trainer, same split)
export NNUNET_EPOCHS=300
nnUNetv2_train 501 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainerPartial -num_gpus 1
SSL_CKPT=ssl/ssl_last.pth nnUNetv2_train 501 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainerPartial   # rename output dir first

# metric (annotated organs only, same protocol as 2025 validation)
python 04_evaluate.py --pred_dir <fold_0/validation> --gt_dir $nnUNet_raw/Dataset501_RaidiumCT/labelsTr \
       --ann_json $nnUNet_raw/Dataset501_RaidiumCT/annotated_labels.json

# final: 5 folds -> nnUNetv2_predict -i work/imagesTs -f 0 1 2 3 4 ... -> python 05_make_submission.py
```
Env knobs: `NNUNET_EPOCHS NNUNET_ITERS NNUNET_VAL_ITERS NNUNET_LR NNUNET_WARMUP SSL_CKPT NNUNET_ANN_JSON`.

## Caveats / next steps
* Val Dice only covers annotated organs (2025: 0.77 val vs 0.59 test) — compare variants *relatively* on the same fold.
* Slices are shuffled with no patient id, so train/val may share patients (optimistic val).
* Verified here only on a synthetic 60-slice dataset on CPU (planning, SSL, 2 epochs of training with SSL init, validation, eval, CSV). **No real-data or GPU run yet**; epoch budgets are untuned.
* Ideas after the A/B: pseudo-labels with per-class confidence gate (2025 Mean-Teacher failed, thresholded self-training untested), ensemble with the old ImageNet DeepLabV3+/UNet++ (they scored 59), TTA without flips.

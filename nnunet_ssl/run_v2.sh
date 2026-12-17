#!/usr/bin/env bash
# One-shot Kaggle run (version mode, <= ~11.5 h). Stages, each with a wall-clock budget derived from TOTAL_H:
#   S0 setup+preprocess+pair mining | S1 short A/B: SSL-init vs scratch (same v2 trainer) | S2 main run with the winner
#   S3 pseudo-labels on 1200 unlabelled + 500 test slices | S4 fine-tune on labelled + pseudo | S5 submissions
# Env: TOTAL_H (11), ARM_MIN (40), DATA_SRC, SSL_SRC, NNUNET_BS (24), FORCE_INIT (ssl|scratch)
set -uo pipefail
W=${W:-/kaggle/working}; REPO=${REPO:-$W/repo/nnunet_ssl}
START=$(date +%s); TOTAL_H=${TOTAL_H:-11}; ARM_MIN=${ARM_MIN:-40}
rem() { echo $(( TOTAL_H*60 - ($(date +%s)-START)/60 )); }
say() { echo; echo "=================== [$(date +%H:%M)] [$(rem) min left] $* ==================="; }

# ---------------- S0 ----------------
say "S0 setup"
[ -n "${SKIP_PIP:-}" ] || pip install -q "nnunetv2==2.8.1" opencv-python-headless pandas scipy
SRC=${DATA_SRC:-/kaggle/input/datasets/imni006/data-challenge/data/raw}
[ -s "$SRC/y_train.csv" ] || SRC=$(dirname "$(find /kaggle/input -name y_train.csv 2>/dev/null | head -1)")
echo "data: $SRC"; mkdir -p $W/data/raw; cd $W/data/raw
ln -sfn $SRC/train-images train-images; ln -sfn $SRC/test-images test-images
ln -sf $SRC/y_train.csv y_train.csv; ln -sf $SRC/annotated_labels.json annotated_labels.json
export nnUNet_raw=$W/nn/raw nnUNet_preprocessed=$W/nn/pre nnUNet_n_proc_DA=4 nnUNet_compile=false
export nnUNet_results=$W/nn/res_setup
mkdir -p $nnUNet_raw $nnUNet_preprocessed $nnUNet_results
cd $REPO && ./install_trainer.sh
python 00_prepare_data.py --data_dir $W/data/raw --work_dir $W/work || exit 1
nnUNetv2_plan_and_preprocess -d 501 -pl nnUNetPlannerResEncM -c 2d --verify_dataset_integrity -np 4 || exit 1
D=Dataset501_RaidiumCT
PLANS=$nnUNet_preprocessed/$D/nnUNetResEncUNetMPlans.json
RAW=$nnUNet_raw/$D; GT=$RAW/labelsTr; ANN=$RAW/annotated_labels.json
python - <<PY
# nnU-Net only creates splits_final.json when training starts -> create the (seeded) 5-fold split now, before any pseudo case exists
import json, os
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.crossval_split import generate_crossval_split
from batchgenerators.utilities.file_and_folder_operations import save_json
folder = "$nnUNet_preprocessed/$D/nnUNetPlans_2d"
ids = sorted(infer_dataset_class(folder).get_identifiers(folder))
sf = "$nnUNet_preprocessed/$D/splits_final.json"
if not os.path.isfile(sf):
    save_json(generate_crossval_split(ids, seed=12345, n_splits=5), sf)
s = json.load(open(sf)); json.dump(s[0]["val"], open("$W/val_cases.json", "w"))
print("cases:", len(ids), "| fold0 train/val:", len(s[0]["train"]), len(s[0]["val"]))
PY
python 00b_mine_pairs.py --labels_dir $GT --out $W/pairs.json | tee $W/pairs_report.txt | tail -25

SSL=${SSL_SRC:-$(find /kaggle/input -path "*ssl/ssl_last.pth" 2>/dev/null | head -1)}
if [ -z "$SSL" ]; then
  say "no SSL checkpoint found -> pre-training 40 epochs"
  python 01_ssl_pretrain.py --plans $PLANS --pool $W/work/all_images --out $W/ssl --epochs 40 --bs 32 && SSL=$W/ssl/ssl_last.pth
fi
echo "SSL checkpoint: ${SSL:-none}"

# helper: train <name> <budget_min> ; env INIT_CKPT / NNUNET_LR / ... set by the caller
train() {  # name budget
  export nnUNet_results=$W/nn/res_$1; export NNUNET_TIME_BUDGET_MIN=$2
  nnUNetv2_train 501 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainerV2 -num_gpus 1 -device ${DEVICE:-cuda}
  local f=$nnUNet_results/$D/nnUNetTrainerV2__nnUNetResEncUNetMPlans__2d/fold_0
  rm -f $f/checkpoint_best.pth $f/checkpoint_latest.pth
  python 03_predict.py --plans $PLANS --ckpt $f/checkpoint_final.pth --in_dir $RAW/imagesTr --cases $W/val_cases.json --out_dir $W/val_$1
  python 04_evaluate.py --pred_dir $W/val_$1 --gt_dir $GT --ann_json $ANN --per_class_json $W/perclass_$1.json --pairs $W/pairs.json | tee $W/eval_$1.txt
}
dice() { awk '/images  mean Dice =/{print $NF; exit}' $W/eval_$1.txt 2>/dev/null || echo 0; }
export NNUNET_EPOCHS=${NNUNET_EPOCHS:-300} NNUNET_ITERS=${NNUNET_ITERS:-250} NNUNET_VAL_ITERS=${NNUNET_VAL_ITERS:-25} NNUNET_BS=${NNUNET_BS:-24}

# ---------------- S1: does SSL help? (same budget, same trainer, same split) ----------------
INIT=scratch; [ -n "$SSL" ] && INIT=ssl
if [ -n "$SSL" ] && [ -z "${FORCE_INIT:-}" ]; then
  say "S1a SSL-init arm"
  ( export INIT_CKPT=$SSL; train arm_ssl $ARM_MIN ) || echo "!! arm_ssl failed"
  say "S1b scratch arm"
  ( unset INIT_CKPT SSL_CKPT; train arm_scratch $ARM_MIN ) || echo "!! arm_scratch failed"
  a=$(dice arm_ssl); b=$(dice arm_scratch); echo "VAL DICE  ssl=$a  scratch=$b"
  python -c "import sys; sys.exit(0 if float('${a:-0}')>=float('${b:-0}') else 1)" && INIT=ssl || INIT=scratch
else
  INIT=${FORCE_INIT:-$INIT}
fi
echo ">>> winner init: $INIT" | tee $W/winner.txt

# ---------------- budgets for the rest ----------------
R=$(( $(rem) - 35 )); MAIN_MIN=$(( R*50/100 - 6 )); C_MIN=$(( R - R*50/100 - 6 ))
echo "budgets: main=$MAIN_MIN min, stageC=$C_MIN min"

# ---------------- S2: main run ----------------
say "S2 main run ($INIT init)"
( [ "$INIT" = ssl ] && export INIT_CKPT=$SSL || unset INIT_CKPT SSL_CKPT; train main $MAIN_MIN ) || echo "!! main failed"
MAINF=$W/nn/res_main/$D/nnUNetTrainerV2__nnUNetResEncUNetMPlans__2d/fold_0/checkpoint_final.pth
mkdir -p $W/pred_main && python 03_predict.py --plans $PLANS --ckpt $MAINF --in_dir $W/work/imagesTs --out_dir $W/pred_main \
  && python 05_make_submission.py --pred_dir $W/pred_main --out $W/submission_main.csv --expect ${N_TEST:-500}

# ---------------- S3: pseudo labels ----------------
say "S3 pseudo labels"
python 02_pseudo_label.py --plans $PLANS --ckpt $MAINF --raw_dir $RAW --train_dir $W/data/raw/train-images \
   --test_dir $W/data/raw/test-images --gate_json $W/perclass_main.json --gate 0.5 --tau 0.9 \
 && nnUNetv2_preprocess -d 501 -plans_name nnUNetResEncUNetMPlans -c 2d -np 4

# ---------------- S4: fine-tune on labelled + pseudo ----------------
say "S4 stage C"
( export INIT_CKPT=$MAINF NNUNET_LR=0.005 NNUNET_WARMUP=2 ENC_LR_MULT=1.0 PSEUDO_SHARE=0.4; train c $C_MIN ) || echo "!! stage C failed"
CF=$W/nn/res_c/$D/nnUNetTrainerV2__nnUNetResEncUNetMPlans__2d/fold_0/checkpoint_final.pth
mkdir -p $W/pred_c && python 03_predict.py --plans $PLANS --ckpt $CF --in_dir $W/work/imagesTs --out_dir $W/pred_c \
  && python 05_make_submission.py --pred_dir $W/pred_c --out $W/submission_pseudo.csv --expect ${N_TEST:-500}

# ---------------- S5: summary ----------------
say "SUMMARY"
for n in arm_ssl arm_scratch main c; do echo "$n: val mean Dice = $(dice $n)"; done
echo "files: $W/submission_main.csv (supervised) | $W/submission_pseudo.csv (after pseudo-label stage)"
echo "=== DONE ==="

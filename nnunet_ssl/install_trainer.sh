#!/usr/bin/env bash
# nnU-Net discovers trainers only inside its own package -> copy ours there.
set -e
DST=$(python -c "import nnunetv2,os;print(os.path.join(os.path.dirname(nnunetv2.__file__),'training','nnUNetTrainer','variants','partial'))")
mkdir -p "$DST"; touch "$DST/__init__.py"
cp "$(dirname "$0")"/trainers/*.py "$DST"/
echo "installed trainers into $DST"

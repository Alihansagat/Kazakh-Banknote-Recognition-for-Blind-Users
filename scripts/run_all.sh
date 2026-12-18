#!/bin/bash
# All training runs. Run from the repo root:  bash scripts/run_all.sh
set -e
for s in 0 1 2; do
  python scripts/train.py --model cnn --seed $s          # baseline, 3 seeds
  python scripts/train.py --model resnet18 --seed $s     # main model, 3 seeds
done
python scripts/train.py --model resnet18 --frozen --seed 0   # frozen feature extractor
python scripts/train.py --model resnet18 --no-aug --seed 0   # regularization test: no augmentation
python scripts/train.py --model mobilenet_v2 --seed 0        # extra pretrained model
python scripts/train.py --model efficientnet_b0 --seed 0     # extra pretrained model

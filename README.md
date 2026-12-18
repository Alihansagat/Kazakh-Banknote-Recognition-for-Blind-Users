# Kazakh Banknote Recognition for Blind Users

CSCI1409 Final Project, **Option A**: does transfer learning work on real phone photos?

**Task.** Given one photo of a Kazakhstani banknote, predict its denomination
(6 classes: 500, 1000, 2000, 5000, 10000, 20000 tenge). The app would speak
the denomination out loud to a blind or low-vision user.

**Main comparison:** a small CNN trained from scratch (baseline) vs a fine-tuned
pretrained ResNet18. **Main metric:** macro-F1 on the test set, 3 seeds (mean ± std).
Additional experiments: ResNet18 as a frozen feature extractor, ResNet18 without data
augmentation, and two more pretrained models (MobileNetV2, EfficientNet-B0).

## Repository layout

```
data/
  test/<class>/         TEST set, 151 images (committed before training, never changed)
  train_pool/<class>/   KBID training images (not pushed, see .gitignore)
  splits.csv            train/val split of train_pool (made by scripts/make_split.py)
scripts/
  make_split.py         train/val split grouped by shooting session
  check_leakage.py      exact + near-duplicate check test vs train/val
  train.py              trains one model (CNN / ResNet18 / MobileNetV2 / EfficientNet-B0)
  run_all.sh            all 10 training runs
  evaluate.py           runs the saved models on the test set once, saves predictions
  metrics.py            recomputes metrics from a saved predictions file (no model needed)
  error_gallery.py      picture + table of all wrong test predictions
runs/<run_id>/          history.csv, loss.png (and best.pt weights for the two final models)
predictions/<run_id>.csv  every test prediction with class probabilities
results/                test_metrics.csv, test_summary.csv, confusion matrices, error analysis
test_labels.csv         one row per test image: label, batch, source url, note
experiments.csv         log of every run, failed ones included
demo.ipynb              one-cell inference demo
requirements.txt
```

Training images (KBID) are not stored in the repo: download them from https://data.mendeley.com/datasets/gyw87k93yb/1 and put the class folders into `data/train_pool/<class>/`.

## Data

### Training and validation: Kazakh Banknote Image Dataset (KBID)
- Source: Yerzhan, M., Sadyk, U. (2025). *Kazakh Banknote Image Dataset*, Mendeley Data, V1. DOI: 10.17632/gyw87k93yb.1 — https://data.mendeley.com/datasets/gyw87k93yb/1. License: CC BY 4.0 (allows reuse with attribution).
- Used folders: `images/<class>` and `own/<class>` for 500, 1000, 2000, 10000, 20000; for 5000 only 100 images (`5000_old` and `5000_new` were not used).
- Not used: `images/Mix` (several notes per photo, no labels).
- Removed: 9 files in `images/1000` that are HEIC images with a `.jpg` name and cannot be read; 1 exact duplicate (same MD5).
- Split: 80/20 train/val, **grouped by shooting session** (photos of one class taken
  less than 2 minutes apart, from EXIF time, stay in the same split), stratified by class.
  Seed 42.

### Test set (my own labeling, committed before any training)
| class | batch A | batch B | total |
|---|---|---|---|
| 500 | 10 | 14 | 24 |
| 1000 | 14 | 12 | 26 |
| 2000 | 6 | 19 | 25 |
| 5000 | 9 | 16 | 25 |
| 10000 | 6 | 20 | 26 |
| 20000 | 13 | 12 | 25 |
| **total** | **58** | **93** | **151** |

- Batch A = 58 photos I collected: part of them I took myself with my phone, part I saved from the internet.
- Batch B = 93 screenshots of banknote images found with Yandex Images search on 2026-12-18,
  **not** from KBID (source noted in `test_labels.csv`).
  Using web photos in the test set was approved by the instructor (Aidyn Abirov) in December 2026 because I had
  only 58 photos of my own.
- Results are reported on the full test set **and** separately on batch A and batch B.
- No synthetic or augmented images in the test set.
- Leakage check: `scripts/check_leakage.py` (MD5 + dHash) found 0 matches between the 151 test images and the train/val images.

### Labeling rules
1. The label is the denomination printed on the note, regardless of design year
   (old and new 5000 are both "5000"; old and new 1000, 2000, 10000, 20000 likewise).
2. Front or back side, either is fine.
3. Several notes in one photo: allowed if they are the same denomination
   (e.g. `10000/web_10000_01.png`, a fan of 10000 notes). If another denomination is
   only partly visible, the label is the main note.
4. Folded, crumpled or partly covered note: kept if a person can still read the denomination;
   otherwise removed.
5. Text overlays, stickers or app interface on web photos: kept (it is real-world noise), noted in `note`.
6. Unclear cases are written in `test_labels.csv` (`note` column) — e.g. `web_500_12.png`: a 500 note with part of a 10000 note at the bottom, labeled 500 because the 500 note is the main object.

### Privacy
No faces, names or serial-number lists of other people. Test photos contain no faces.

## Experiments
All choices (best epoch, which model is best) were made on **val**; the test set was evaluated once at the end.
Main comparison with 3 seeds (0, 1, 2), mean ± std; other runs use seed 0. Metric: macro-F1.

| Model | Val | Test (151) | Test batch A (58) | Test batch B (93) |
|---|---|---|---|---|
| Small CNN from scratch (baseline) | 0.870 ± 0.020 | 0.717 ± 0.018 | 0.763 ± 0.019 | 0.704 ± 0.018 |
| **ResNet18 fine-tuned** | **0.947 ± 0.016** | **0.871 ± 0.008** | 0.881 ± 0.037 | 0.865 ± 0.032 |
| ResNet18 frozen feature extractor | 0.680 | 0.627 | 0.567 | 0.660 |
| ResNet18 fine-tuned, no augmentation | 0.906 | 0.766 | 0.731 | 0.780 |
| MobileNetV2 fine-tuned | 0.964 | 0.907 | 0.922 | 0.894 |
| EfficientNet-B0 fine-tuned | 0.951 | 0.910 | 0.933 | 0.894 |

- **Main result:** the fine-tuned ResNet18 beats the CNN trained from scratch by +0.15 test macro-F1.
- **Augmentation helps:** +0.11 test macro-F1 for ResNet18 (seed 0: 0.872 vs 0.766).
- **Negative result:** the frozen ResNet18 feature extractor (0.627) is worse than the CNN from scratch.
- All models drop from val to test because val comes from the same dataset as train (domain shift).
- Loss curves: `runs/<run_id>/loss.png`. Full log: `experiments.csv`. Per-run test numbers: `results/test_metrics.csv`.

### Error analysis (ResNet18, seed 0: 19 errors of 151)
18 of 19 errors are confusions between the three blue-grey notes 500, 10000 and 20000. The model relies mostly on
colour, not on the printed number. See `results/errors_resnet18_s0.png` and `results/errors_resnet18_s0.csv`.

## Reproducibility
- Hardware: Apple M1, 8 GB RAM (PyTorch MPS backend)
- Python 3.13, library versions in `requirements.txt`
- Commands (from the repo root):
```bash
pip install -r requirements.txt
python scripts/make_split.py --root data/train_pool --out data/splits.csv   # train/val split, seed 42
python scripts/check_leakage.py --splits data/splits.csv --test data/test     # 0 matches expected
bash scripts/run_all.sh                                                       # all 10 training runs
python scripts/evaluate.py --runs runs/*/                                     # test set, once
python scripts/metrics.py predictions/resnet18_s0.csv                         # recompute a number from saved predictions
python scripts/error_gallery.py predictions/resnet18_s0.csv                   # error picture + table
```
Single runs: `python scripts/train.py --model resnet18 --seed 0` (options: `--model cnn|resnet18|mobilenet_v2|efficientnet_b0`, `--frozen`, `--no-aug`).

## Trained weights
- ResNet18 fine-tuned, seed 0: [`runs/resnet18_s0/best.pt`](runs/resnet18_s0/best.pt)
- MobileNetV2 fine-tuned, seed 0: [`runs/mobilenet_v2_s0/best.pt`](runs/mobilenet_v2_s0/best.pt)

## Demo
Open `demo.ipynb`, set `IMAGE` to any banknote photo and run the cell. It prints the probability of each
class and the answer, e.g. `Answer: 5000 tenge (confidence 0.99)`. Below the 0.6 confidence threshold it
asks to take the photo again.

## AI use
I used Claude (Anthropic) as an assistant: explaining concepts, drafting the scripts and this README,
organising the data folders, and proposing labels and error causes, which I checked by hand.
I ran the training and the test evaluation myself. Details are in the report.

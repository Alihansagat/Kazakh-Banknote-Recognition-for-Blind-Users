# Kazakh Banknote Recognition for Blind Users

> DRAFT written with Claude as a template. Replace every `TODO` with your own
> numbers and words, and check every sentence: you must be able to defend it.

CSCI1409 Final Project, **Option A**: does transfer learning work on real phone photos?

**Task.** Given one photo of a Kazakhstani banknote, predict its denomination
(6 classes: 500, 1000, 2000, 5000, 10000, 20000 tenge). The app would speak
the denomination out loud to a blind or low-vision user.

**Main comparison:** a small CNN trained from scratch (baseline) vs a fine-tuned
pretrained ResNet18. **Main metric:** macro-F1 on the test set, 3 seeds (mean ± std).

## Repository layout

```
data/
  test/<class>/         TEST set, 151 images (committed before training, never changed)
  train_pool/<class>/   KBID training images (not pushed, see .gitignore)
  splits.csv            train/val split of train_pool (made by scripts/make_split.py)
scripts/
  make_split.py         train/val split grouped by shooting session
  check_leakage.py      exact + near-duplicate check test vs train/val
test_labels.csv         one row per test image: label, batch, source url, note
experiments.csv         log of every run, failed ones included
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
  Seed 42. Result: TODO table from `make_split.py` output.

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
3. Several notes in one photo: allowed only if they are all the same denomination;
   photos with different denominations are not used.
4. Folded, crumpled or partly covered note: kept if a person can still read the denomination;
   otherwise removed.
5. Text overlays, stickers or app interface on web photos: kept (it is real-world noise), noted in `note`.
6. Unclear cases are written in `test_labels.csv` (`note` column) — e.g. `web_500_12.png`: a 500 note with part of a 10000 note at the bottom, labeled 500 because the 500 note is the main object.

Examples: TODO (put 1–2 small images per rule here).

### Privacy
No faces, names or serial-number lists of other people. Test photos contain no faces.

## Experiments
| # | model | aug | seeds | val macro-F1 | test macro-F1 (all / own / web) |
|---|---|---|---|---|---|
| 1 | small CNN from scratch (baseline) | yes | 3 | TODO | TODO |
| 2 | ResNet18 fine-tuned | yes | 3 | TODO | TODO |
| 3 | ResNet18 frozen feature extractor | yes | 1 | TODO | TODO |
| 4 | ResNet18 fine-tuned | **no** | 1 | TODO | TODO |

All runs, including failed ones: `experiments.csv`.

## Reproducibility
- Hardware: Apple M1, 8 GB RAM (PyTorch MPS)
- Python 3.13, library versions in `requirements.txt`
- Commands: TODO (one line per result)

## Trained weights
TODO link

## Demo
TODO one-cell notebook: path to a photo → predicted denomination + confidence.

## AI use
TODO: which tools, for what, and that I checked the output.

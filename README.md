# Cloud-Type Classification from All-Sky Camera Images

An image classification pipeline that assigns one of seven cloud types to fisheye (180°) sky-camera images. Built in one day at the TU Berlin ML Hackathon (12 December 2026) as team "OutliersYou".

**Result:** 96.8% macro-F1 on the public validation leaderboard. The held-out estimate of the final ensemble, measured with grouped cross-validation, was 0.962.

## Problem

- 1,733 fisheye sky images (769 x 769 px, RGBA), split into 1,381 labelled training images and 352 unlabelled validation and test images.
- Seven classes: Clear sky, Cumulonimbus/Nimbostratus, Cumulus, Stratocumulus/Altostratus, Stratus, Cirrostratus/Cirrus, Altocumulus/Cirrocumulus.
- The organisers split the data by observation day, so the model has to generalise to days it has never seen.
- Metric: macro-F1. All classes count equally, although the data is imbalanced (491 Sc/As images versus 60 Ac/Cc images).

## Approach

1. **Preprocessing.** The transparent area outside the sky circle is filled with black, every image is resized to 448 x 448 once, and the whole dataset is cached as a single NumPy array so that training does not re-read the PNGs.
2. **Frozen pretrained features.** Eight pretrained backbones (ConvNeXt, DINOv2, Swin, ResNet, EfficientNet, ViT, VGG) turn each image into a feature vector, and six classifiers are compared on top (logistic regression, linear and RBF SVM, LightGBM, random forest, kNN). Logistic regression on ConvNeXt-Small + DINOv2 ViT-S features was best, at about 0.90.
3. **Leakage-aware validation.** Frames from the same day look almost identical, so a random split overestimates the score. Near-duplicate frames were clustered into 457 groups, and all model selection used 5-fold `StratifiedGroupKFold` on those groups. The cross-validation estimates matched the leaderboard closely.
4. **Fine-tuning.** ConvNeXt-Tiny (384 px) and Swin-Tiny (448 px) were fine-tuned end to end on a 4 GB laptop GPU with mixed precision, AdamW with a one-cycle schedule, class-weighted cross-entropy and label smoothing. Augmentation used full 0-360° rotation, flips, zoom and colour jitter, because a sky image has no "up".
5. **Test-time augmentation.** Each prediction is averaged over 8 views (4 rotations x mirror).
6. **Pseudo-labelling.** Unlabelled images predicted with at least 90% confidence were added to training for one extra model, which helps the model adapt to unseen days.
7. **Ensemble.** 0.35 x fine-tuned ConvNeXt-Tiny + 0.35 x fine-tuned Swin-Tiny + 0.30 x logistic regression on frozen features. Blend weights were chosen on a held-out fold.

```
images ─► preprocess (mask, resize, cache) ─┬─► frozen backbones ─► logistic regression ──┐
                                            ├─► fine-tuned ConvNeXt-Tiny  (8x TTA) ───────┼─► weighted blend ─► prediction
                                            └─► fine-tuned Swin-Tiny      (8x TTA) ───────┘
```

## Results

Held-out macro-F1 on unseen groups of days:

| Model | Macro-F1 |
|---|---|
| Frozen ConvNeXt-S + logistic regression | 0.903 |
| Fine-tuned ConvNeXt-Tiny | 0.935 |
| Fine-tuned Swin-Tiny | 0.938 |
| ConvNeXt-Tiny + logistic regression | 0.955 |
| ConvNeXt-Tiny + Swin-Tiny + logistic regression (final) | 0.962 |

The full comparison of all backbones and classifiers is in [model_comparison.md](model_comparison.md). The CSV files in [dashboard/](dashboard/) contain the per-class F1 scores, the confusion matrix and the version history. The hardest pairs were Stratocumulus/Altostratus versus Stratus, and Cumulus versus Stratocumulus.

## Tech stack

Python, PyTorch, timm, torchvision, scikit-learn, LightGBM, NumPy, pandas, Pillow.

## Repository layout

| File | Purpose |
|---|---|
| `prep_cache.py` | Composite and resize all images to 448 px, write `cache/` |
| `extract_features.py`, `extract_cpu_tv.py` | Frozen backbone features with 8x TTA, write `feats/` |
| `make_groups.py` | Cluster near-duplicate frames and build grouped CV folds |
| `train_linear.py`, `eval_frozen.py`, `eval_classifiers.py` | Classifiers on frozen features, grouped CV |
| `finetune.py` | GPU fine-tuning (5 folds, one fold, or full data, optional pseudo-labels) |
| `blend.py`, `blend3.py`, `make_*.py` | Blend weight search and ensemble candidates |
| `predict.py` | Inference on new images with the saved ensemble |
| `models/config.json` | Ensemble definition used by `predict.py` |

The dataset, cached arrays and trained weights are not included in this repository. The dataset belongs to the hackathon organisers, and the weights are about 330 MB.

## How to run

Install the dependencies (a CUDA GPU is recommended for training):

```bash
pip install -r requirements.txt
```

Place the dataset in `skyclass-dataset/` (with `images/` and `manifest.csv`), then run the pipeline:

```bash
python prep_cache.py
python extract_features.py convnext_small.fb_in22k_ft_in1k_384 vit_small_patch14_dinov2.lvd142m
python make_groups.py
python train_linear.py
python finetune.py convnext_tiny.in12k_ft_in1k_384 384 15 16 full
python finetune.py swin_tiny_patch4_window7_224.ms_in22k_ft_in1k 448 15 16 full
```

Predict a folder (or a `.zip`) of new images with the trained ensemble:

```bash
python predict.py --images path/to/images --out predictions.csv
```

The output has the columns `image_id,prediction`, where prediction is the class index 0-6. PNG, JPG, BMP and TIFF are supported. Unreadable files are skipped and listed in `<out>.unreadable.txt`. Prediction of 352 images takes about 2 minutes on an RTX 3050 and also works on CPU, more slowly.

## Credits

Built as a team at the TU Berlin ML Hackathon 2026. The dataset and challenge were provided by the hackathon organisers. Pretrained weights come from the timm and torchvision model zoos.

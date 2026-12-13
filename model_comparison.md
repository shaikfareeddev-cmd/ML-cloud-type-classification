# Cloud-type classification: model comparison

**Metric:** macro-F1 over 7 classes. **CV:** grouped 5-fold on the 1,381 training images. Groups are 457 clusters of near-duplicate frames (agglomerative clustering on ConvNeXt+DINOv2 features, cosine distance 0.05). This roughly reproduces the organisers' day-grouped split and keeps scores honest.
All models use rotation/flip test-time augmentation (8 views on the GPU; 2 views for the CPU-extracted torchvision models), since sky images have no preferred orientation. Images are composited onto black and resized from 769 to 448 px.

## Frozen pretrained backbones + classifier (grouped 5-fold CV)

| Backbone | Type | Input | LogReg | Linear SVM | RBF SVM | Random Forest (500) | kNN (k=7) | LightGBM (PCA-128) |
|---|---|---|---|---|---|---|---|---|
| ConvNeXt-Small (in22k→in1k) | CNN | 384 | **0.9025** | 0.9023 | 0.8946 | 0.8380 | 0.8067 | 0.8741 |
| Swin-Tiny (torchvision) | Transformer | 224 | 0.8953 | 0.8751 | 0.8820 | 0.8264 | 0.8067 | 0.8410 |
| ResNet50 | CNN | 384 | 0.8945 | 0.8728 | 0.8706 | 0.8467 | 0.8261 | 0.8478 |
| DINOv2 ViT-S/14 (self-supervised) | Transformer | 448 | 0.8898 | 0.8872 | 0.8792 | 0.8558 | 0.8203 | 0.8728 |
| EfficientNet-B0 | CNN | 384 | 0.8861 | 0.8704 | 0.8643 | 0.8465 | 0.8296 | 0.8472 |
| EfficientNetV2-S (in21k→in1k) | CNN | 384 | 0.8758 | | | | | 0.8574 |
| VGG16 (torchvision) | CNN | 224 | 0.8389 | | | | | 0.8118 |
| ViT-B/16 (torchvision, supervised) | Transformer | 224 | 0.8831 | | | | | 0.8552 |
| ConvNeXt-S + DINOv2-S (concatenated) | | | 0.9031 | | | | | |
| ConvNeXt-S + DINOv2-S + EffNetV2-S (concatenated) | | | 0.8921 | | | | | |

Logistic regression is best or tied for every backbone, which is why it is the frozen part of the ensemble. Pretrained features are already close to linearly separable; with only ~1.4k training images, tree models (Random Forest, LightGBM) and kNN lose 3-10 points.

## Fine-tuned models (GPU: RTX 3050 4 GB, fp16, 15 epochs, AdamW + one-cycle, label smoothing 0.1, class-weighted CE, random 0-360° rotation / flip / zoom / colour augmentation)

| Model | Holdout macro-F1 (grouped fold 0, 255 images) |
|---|---|
| Frozen ConvNeXt-S + DINOv2-S LogReg (reference, same fold) | 0.9154 |
| Fine-tuned ConvNeXt-Tiny (in12k→in1k) @384 | 0.9352 (0.9514 at epoch 12) |
| Fine-tuned Swin-Tiny (in22k→in1k) @448 | 0.9377 (0.9478 at epoch 12) |
| Fine-tuned EfficientNet-B0 @384 (12 epochs) | 0.8143 |
| Fine-tuned ResNet50 @384 (10 epochs) | 0.7929 |
| Fine-tuned ConvNeXt-Tiny @448 (10 epochs) | 0.9415 (best single model; did not improve the blend) |
| Blend 0.7 ConvNeXt-T + 0.3 LogReg (v3-v5 recipe) | 0.9554 |
| Blend 0.35 ConvNeXt-T + 0.35 Swin-T + 0.3 LogReg (v6) | 0.9618 |
| **Blend 0.25 ConvNeXt-T + 0.30 Swin-T + 0.40 LogReg + 0.05 EffNet-B0 (c13)** | **0.9641** |

## Submitted versions (files in `submissions/`)

| Version | What | CV |
|---|---|---|
| v1 | Frozen ConvNeXt-S + LogReg | 0.899 (random CV) / 0.9025 (grouped) |
| v2 | Frozen ConvNeXt-S + DINOv2-S + LogReg | 0.9031 grouped |
| v3 | 0.7 fine-tuned ConvNeXt-T (fold-0 model) + 0.3 v2 | 0.9554 on fold 0 |
| v4 | v3 recipe, fine-tuned model also trained on 100% of train | same recipe |
| v5 | v4 + a 2nd ConvNeXt-T seed trained with 212 confident val/test pseudo-labels | same recipe; top 3 on the validation leaderboard |
| **v6 (current submission.csv)** | 0.35 fine-tuned ConvNeXt-T + 0.35 fine-tuned Swin-T + 0.3 frozen LogReg | **0.9618** on fold 0 |

**Final submission models (v6):** fine-tuned ConvNeXt-Tiny (full data + pseudo-label run), fine-tuned Swin-Tiny @448, and logistic regression on frozen ConvNeXt-Small + DINOv2-S features, all with 8-way rotation/flip TTA.

Note: the older CNNs (EfficientNet-B0, ResNet50) fine-tune much worse than ConvNeXt-T / Swin-T in the same short schedule (in1k-only pretraining vs in12k/in22k, fewer epochs).

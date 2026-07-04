# Automated Brain Tumor MRI Classification Using Deep Learning

Multi-class classification of brain MRI scans into **glioma**, **meningioma**, **pituitary tumor**, and **no tumor** using a baseline CNN and a ResNet-50 transfer-learning model, built in PyTorch.

## Dataset

[Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumormri-dataset) (Nickparvar, 2021). Not included in this repo — download separately and point `TRAIN_DIR` / `TEST_DIR` to the `Training/` and `Testing/` folders.

## Models

| Model | Input size | Epochs | LR | Notes |
|---|---|---|---|---|
| Baseline CNN | 128×128 | 5 | 1e-3 | 3 conv blocks (16/32/64 filters) → FC(128) → 4 classes |
| ResNet-50 | 224×224 | 10 | 1e-4 | ImageNet-pretrained backbone frozen; custom FC head (2048→256→4) fine-tuned |

## Results (Test Set)

| Model | Accuracy | Macro F1 | Glioma F1 | Meningioma F1 | Pituitary F1 | No Tumor F1 |
|---|---|---|---|---|---|---|
| Baseline CNN | 0.83 | 0.82 | 0.84 | 0.61 | 0.93 | 0.88 |
| ResNet-50 | 0.82 | 0.80 | 0.84 | 0.59 | 0.91 | 0.87 |

Meningioma is the persistent weak point for both models, most often confused with glioma — consistent with known difficulty separating extra-axial from intra-axial tumors on single-slice MRI. ResNet-50 reaches higher validation accuracy (93–94%) than the baseline but a comparable/lower test accuracy, indicating some distribution shift between the training and Kaggle-provided test split.

## Repo contents

- `final_fixed.py` — training/evaluation script (baseline CNN + ResNet-50)


## Notes on this version

This script fixes an issue present in an earlier draft where the train/validation `Subset`s shared a single underlying `ImageFolder` instance, causing the validation transform to silently overwrite the training transform (so augmentation never actually applied during training). It also adds `WeightedRandomSampler`-based class-weighted sampling to address class imbalance, per the methodology described in the report.

## Future Work

- Brain-region cropping to reduce background artifacts
- Fine-tuning (unfreezing) the ResNet-50 backbone after warm-up
- Grad-CAM for interpretability
- Multi-modal MRI (T1/T2/FLAIR) and multi-plane/volumetric input

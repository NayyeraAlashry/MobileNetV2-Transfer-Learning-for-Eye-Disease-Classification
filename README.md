# Retinal Eye Disease Classification Using MobileNetV2

This repository adapts the MobileNetV2 transfer-learning approach from Ragab et al. (2022) to classify retinal fundus images into four classes: cataract, diabetic retinopathy, glaucoma, and normal. A small CNN trained from scratch is used as the baseline, and partial fine-tuning of MobileNetV2 is evaluated as the improvement over the paper model.

## Dataset
- Source: [Eye Diseases Classification on Kaggle](https://www.kaggle.com/datasets/gunavenkatuday/eye-diseases-classification)
- Total images: 4,217
- Classes: cataract (1,038), diabetic_retinopathy (1,098), glaucoma (1,007), normal (1,074)
- Split: 70% train (2,951), 15% validation (632), 15% test (634)

The split is created in code with a fixed seed (42) and is identical for every model and every experiment, so all results are measured on the same 634 test images. Images stay in their class folders under `data/`. The split is random, not stratified.

## Preprocessing
- Resize to 224 x 224, convert to RGB, normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- Augmentation (fine-tuned model, training set only): horizontal flip (p = 0.5), rotation up to 15 degrees, ColorJitter (brightness 0.1, contrast 0.1)

## Models
| Model | Architecture | Trainable params | Optimizer | Epochs |
|---|---|---:|---|---:|
| Baseline CNN | Conv(3->16) + Conv(16->32), each with ReLU and MaxPool, global average pooling, Linear(32->4) | 5,220 | Adam, lr 1e-3 | 3 |
| Frozen MobileNetV2 (paper model) | ImageNet backbone frozen, Linear(1280->4) head | 5,124 | Adam, lr 1e-3 | 3 |
| Fine-tuned MobileNetV2 (improvement) | Last two backbone blocks (`features[17:]`) unfrozen, head: Dropout(0.3), Linear(1280->256), ReLU, Dropout(0.2), Linear(256->4) | 1,215,044 | Adam, lr 1e-4 | 5 |

All models use cross-entropy loss and batch size 32, and were trained on CPU.

## Results
| Model | Test accuracy | Test loss | Macro F1 |
|---|---:|---:|---:|
| Baseline CNN | 43.69% | 1.2431 | 0.4136 |
| Frozen MobileNetV2 | 83.44% | 0.4703 | - |
| Fine-tuned MobileNetV2 (seed 42) | 89.43% | 0.2988 | 0.8939 |

### Fine-tuned model across three seeds
The split stays fixed; the seed changes only training randomness (head initialization, shuffle order, augmentation, and dropout).

| Seed | Test accuracy | Test loss |
|---|---:|---:|
| 42 | 89.43% | 0.2988 |
| 123 | 89.43% | 0.2829 |
| 999 | 90.38% | 0.2884 |
| **Mean +/- std** | **89.75% +/- 0.45%** | |

The lowest seed is about 6 percentage points above the frozen paper model. An earlier attempt that added augmentation and a wider head on a frozen backbone did not improve on the paper model, which led to partial fine-tuning.

### Per-class results (test set, n = 634)
| Class | Baseline F1 | Fine-tuned precision | Fine-tuned recall | Fine-tuned F1 | Support |
|---|---:|---:|---:|---:|---:|
| Cataract | 0.5271 | 0.9264 | 0.8882 | 0.9069 | 170 |
| Diabetic retinopathy | 0.2927 | 0.9610 | 0.9548 | 0.9579 | 155 |
| Glaucoma | 0.3636 | 0.8052 | 0.8794 | 0.8407 | 141 |
| Normal | 0.4709 | 0.8834 | 0.8571 | 0.8701 | 168 |
| Macro average | 0.4136 | 0.8940 | 0.8949 | 0.8939 | 634 |

### Figures
Fine-tuned MobileNetV2 (seed 42):

![Training curves](training_curves.png)
![Confusion matrix](confusion_matrix.png)

Baseline CNN:

![Baseline training curves](baseline_training_curves.png)
![Baseline confusion matrix](baseline_confusion_matrix.png)

## Notebooks
- `01_data_exploration.ipynb`: class counts, image sizes, and sample images
- `02_preprocessing_pipeline.ipynb`: transforms, split, and data loaders
- `03_baseline_model.ipynb`: baseline CNN, classification report, and confusion matrix
- `04_paper_model.ipynb`: frozen MobileNetV2 (paper model)
- `05_bonus_improvement.ipynb`: fine-tuned MobileNetV2 on three seeds, training curves, classification report, and confusion matrix
- `06_demo_app.py`: Gradio demo

## Run the demo
1. Install dependencies: `pip install -r requirements.txt`
2. Keep `mobilenet_v2_finetuned.pth` next to `06_demo_app.py` (these are the seed 42 weights)
3. Run `python 06_demo_app.py` and open the local URL printed by Gradio

To re-run the notebooks, download the dataset from Kaggle and extract it into `data/` with one folder per class.

## Limitations
- Short CPU training (3 to 5 epochs)
- Random split, not stratified; no check for multiple images of the same patient
- Single dataset; results may not transfer to other fundus datasets
- Educational project only, not a medical diagnostic tool

## Reference
Ragab, M., Alshehri, S., Abdel Azim, G., Aldawsari, H. M., Noor, A., Alyami, J., & Abdel-khalek, S. (2022). COVID-19 identification system using transfer learning technique with Mobile-NetV2 and chest X-ray images. *Frontiers in Public Health*, 10, 819156. https://doi.org/10.3389/fpubh.2022.819156

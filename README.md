# Retinal Eye Disease Classification Using MobileNetV2

This repository re-implements the MobileNetV2 transfer-learning model from Ragab et al. (2022), originally used for binary COVID-19 vs. normal chest X-ray classification, and applies it to a different task of the same type: classifying retinal fundus images into four classes (cataract, diabetic retinopathy, glaucoma, normal). The paper model is compared with a simple CNN baseline trained from scratch, and a modified MobileNetV2 is evaluated as an improvement over the paper model.

## Reference Paper
Ragab, M., Alshehri, S., Abdel Azim, G., Aldawsari, H. M., Noor, A., Alyami, J., & Abdel-khalek, S. (2022). COVID-19 identification system using transfer learning technique with Mobile-NetV2 and chest X-ray images. *Frontiers in Public Health*, 10, 819156. https://doi.org/10.3389/fpubh.2022.819156

- Task: binary classification (COVID-19 vs. normal) of chest X-ray images
- Data: Dataset A (309 images) and Dataset B (516 images)
- Model: ImageNet-pretrained MobileNetV2, global average pooling, dropout, and a dense softmax layer, trained in two stages (frozen backbone, then fine-tuning at a lower learning rate)
- Results (Tables 5 to 8): final accuracy 95.08% (Dataset A) and 100% (Dataset B); ROC AUC 0.95 and 1.0. The paper uses a 20% validation split and no separate test set, so these are validation results.

## Dataset
- Source: [Eye Diseases Classification on Kaggle](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification) by Guna Venkat Doddi
- Total images: 4,217
- Classes: cataract (1,038), diabetic_retinopathy (1,098), glaucoma (1,007), normal (1,074)
- Split: 70% train (2,951), 15% validation (632), 15% test (634)

The split is created in code with a fixed seed (42) and is identical in every notebook, so all models are evaluated on the same 634 test images. Images stay in their class folders under `data/`. The split is random, not stratified. The validation set is used to monitor training and choose settings; the test set is used once at the end.

## Preprocessing
All models: resize, convert to RGB, and normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`. Augmentation is applied to the training set only.

| | Baseline CNN | Paper model (04) | Improved model (05) |
|---|---|---|---|
| Input size | 224 x 224 | 128 x 128 | 224 x 224 |
| Augmentation | None | Paper Table 4: horizontal and vertical flip, rotation up to 90 degrees, width shift 0.16, height shift 0.5, zoom up to 2x, brightness 0.5 to 1.0 | Horizontal flip, rotation up to 15 degrees, brightness and contrast jitter 0.1 |

## Models and Hyperparameters

| Setting | Paper (Ragab et al.) | Paper model (ours, 04) | Improved model (05) | Baseline CNN (03) |
|---|---|---|---|---|
| Backbone | MobileNetV2, ImageNet | MobileNetV2, ImageNet | MobileNetV2, ImageNet | 2 conv layers, from scratch |
| Head | Avg pooling, dropout, dense softmax | Avg pooling, Dropout(0.5), Linear(1280->4) | Avg pooling, Dropout(0.3), Linear(1280->256), ReLU, Dropout(0.2), Linear(256->4) | Avg pooling, Linear(32->4) |
| Stage 1 | Frozen backbone, Adam lr 1e-3, 10 epochs | Frozen backbone, Adam lr 1e-3, 10 epochs | - | - |
| Stage 2 | Fine-tuning, lr 1e-5, 31 epochs (layers unfrozen not stated) | Full backbone unfrozen, lr 1e-5, 5 epochs | Last blocks (`features[17:]`) unfrozen, Adam lr 1e-4, 5 epochs | Adam lr 1e-3, 3 epochs |
| Batch size | 30 (32 in the data generator description) | 30 | 32 | 32 |
| Dropout | 0.3 to 0.5 | 0.5 | 0.3 and 0.2 | - |
| Loss | Binary cross-entropy (text) with categorical class mode | Cross-entropy | Cross-entropy | Cross-entropy |
| Trainable params | - | 5,124 (stage 1), 2,228,996 (stage 2) | 1,215,044 | 5,220 |
| Framework | Keras | PyTorch | PyTorch | PyTorch |

Baseline layers: Conv(3->16, 3x3) + ReLU + MaxPool, Conv(16->32, 3x3) + ReLU + MaxPool, global average pooling, Linear(32->4).

### Differences from the paper
- Stage 2 runs 5 epochs instead of 31. Training is on CPU, where one stage 2 epoch takes about 5 minutes; 31 epochs for three seeds would take more than 20 hours.
- The paper rescales pixels to [0, 1] with feature-wise centering; ImageNet normalization is used here because the PyTorch pretrained weights expect it.
- The paper uses a validation split only (20%); this project adds a separate test set.
- Four output classes instead of two.
- The width shift in the paper is [-20, 20] pixels; at 128 x 128 this is approximated as a fraction of 0.16.
- The paper does not say which layers are unfrozen in fine-tuning; unfreezing the whole backbone in stage 2 is our assumption.
- BatchNorm: in Keras, `trainable = False` also keeps BatchNorm layers in inference mode. In PyTorch, `model.train()` still updates BatchNorm running statistics while the backbone weights are frozen, so stage 1 is not identical to the paper. This may contribute to the lower accuracy.

### Inconsistencies in the paper and our choices
| Topic | What the paper says | Our choice |
|---|---|---|
| Optimizer | RMSprop lr 1e-4 (method steps) and Adam lr 1e-3 / 1e-5 (Evaluation Results) | Adam, from the Evaluation Results section where the experiments are described |
| Batch size | 32 (data generator) and 30 (Evaluation Results) | 30 |
| Dropout | 0.3 and 0.4 (abstract), 0.4 and 0.5 (Evaluation Results), 0.5 (Dataset B 10-epoch run) | 0.5 |
| Head | "conv2d + dropout + softmax" (Figure 2 text) and "average pooling + dense" (method steps) | Average pooling + dropout + dense. This matches the paper's 2,562 trainable parameters (1280 x 2 + 2); ours has 5,124 (1280 x 4 + 4) |
| Loss | `binary_crossentropy` with `class_mode="categorical"` | Cross-entropy over 4 classes |
| Accuracy on Dataset A | 95.8% (abstract), 95.08% (Table 5), 99.9% (conclusion); the Table 7 confusion matrix (19 2 / 0 11) gives 93.75% | Table 5 values are reported |

## Results (our models: test set, n = 634)

| Model | Seeds | Accuracy | F1 (macro for ours) | AUC (macro OvR for ours) |
|---|---|---:|---:|---:|
| Paper, Dataset A (reported) | - | 95.08% | 0.950 | 0.95 |
| Paper, Dataset B (reported) | - | 100% | 1.000 | 1.00 |
| Baseline CNN | 42 | 43.69% | 0.4136 | 0.7053 |
| Paper model (ours) | 42, 123, 999 | 70.24% +/- 0.15% | 0.6970 (seed 42) | 0.9069 (seed 42) |
| Improved model | 42, 123, 999 | 89.75% +/- 0.45% | 0.8939 (seed 42) | 0.9838 (seed 42) |

Paper results come from its Tables 5, 6 and 8. They are binary (not macro), measured on the paper's validation split, and on a different dataset (chest X-rays), so they are not directly comparable.

### Results per seed
The split stays fixed; the seed changes only training randomness (head initialization, shuffle order, augmentation and dropout).

| Seed | Paper model accuracy | Paper model loss | Improved model accuracy | Improved model loss |
|---|---:|---:|---:|---:|
| 42 | 70.03% | 0.7318 | 89.43% | 0.2988 |
| 123 | 70.35% | 0.7499 | 89.43% | 0.2829 |
| 999 | 70.35% | 0.7385 | 90.38% | 0.2884 |
| **Mean +/- std** | **70.24% +/- 0.15%** | | **89.75% +/- 0.45%** | |

### Per-class results (seed 42)

| Class | Metric | Baseline | Paper model | Improved model |
|---|---|---:|---:|---:|
| Cataract | Precision | 0.4700 | 0.8274 | 0.9264 |
| | Recall (sensitivity) | 0.6000 | 0.8176 | 0.8882 |
| | Specificity | 0.7522 | 0.9375 | 0.9741 |
| | F1 | 0.5271 | 0.8225 | 0.9069 |
| Diabetic retinopathy | Precision | 0.6000 | 0.7117 | 0.9610 |
| | Recall (sensitivity) | 0.1935 | 0.7484 | 0.9548 |
| | Specificity | 0.9582 | 0.9019 | 0.9875 |
| | F1 | 0.2927 | 0.7296 | 0.9579 |
| Glaucoma | Precision | 0.3902 | 0.6000 | 0.8052 |
| | Recall (sensitivity) | 0.3404 | 0.6596 | 0.8794 |
| | Specificity | 0.8479 | 0.8742 | 0.9391 |
| | F1 | 0.3636 | 0.6284 | 0.8407 |
| Normal | Precision | 0.3975 | 0.6486 | 0.8834 |
| | Recall (sensitivity) | 0.5774 | 0.5714 | 0.8571 |
| | Specificity | 0.6845 | 0.8884 | 0.9592 |
| | F1 | 0.4709 | 0.6076 | 0.8701 |

## Improvement (bonus)
Compared with the paper model, the improved model:
- uses 224 x 224 input instead of 128 x 128,
- unfreezes only the last backbone blocks with a higher learning rate (1e-4) instead of the whole backbone at 1e-5,
- uses a wider head with two dropout layers,
- uses milder augmentation.

Both models use the same split and three seeds each. The improved model was chosen on validation accuracy (about 89% vs. about 73% for the paper model). Mean test accuracy rose from 70.24% to 89.75%. The changes were tested together, so the gain cannot be attributed to any single change. A likely factor is the higher input resolution, since fundus lesions are small, but this was not tested separately. Neither model was run on the paper's dataset, so no claim is made of beating the paper itself.

## Figures
Paper model (seed 42; the dashed line marks the start of stage 2):

![Paper model training curves](paper_training_curves.png)
![Paper model confusion matrix](paper_confusion_matrix.png)

Improved model (seed 42):

![Training curves](training_curves.png)
![Confusion matrix](confusion_matrix.png)

Baseline CNN:

![Baseline training curves](baseline_training_curves.png)
![Baseline confusion matrix](baseline_confusion_matrix.png)

## Notebooks
- `01_data_exploration.ipynb`: class counts, image sizes, and sample images
- `02_preprocessing_pipeline.ipynb`: transforms, split, and data loaders
- `03_baseline_model.ipynb`: baseline CNN, curves, classification report, confusion matrix, sensitivity, specificity and AUC
- `04_paper_model.ipynb`: paper MobileNetV2 with two-stage training on three seeds, curves, classification report, confusion matrix, sensitivity, specificity and AUC
- `05_bonus_improvement.ipynb`: improved MobileNetV2 on three seeds, curves, classification report, confusion matrix, sensitivity, specificity and AUC
- `06_demo_app.py`: Gradio demo using the improved model

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification), extract it, and rename (or move) the extracted folder to `data/` next to the notebooks, so that it contains the four class folders:
   ```
   data/
     cataract/
     diabetic_retinopathy/
     glaucoma/
     normal/
   ```
3. Run the notebooks in order (01 to 05)

### Run the demo
1. Keep `mobilenet_v2_finetuned.pth` (improved model, seed 42) next to `06_demo_app.py`
2. Run `python 06_demo_app.py` and open the local URL printed by Gradio

The dataset and the weights of the baseline and paper models are not included in the repository because of their size. Running the notebooks recreates them.

## Limitations
- Short CPU training; stage 2 of the paper model ran 5 epochs instead of 31 and validation accuracy was still rising, so the paper model is likely undertrained
- The baseline was trained for only 3 epochs and was still improving
- Random split, not stratified; no check for multiple images of the same patient across splits
- The improvement combines several changes, so their individual effects are unknown; part of the gap may come from the paper model's shortened training
- Single dataset; results may not transfer to other fundus datasets
- Educational project only, not a medical diagnostic tool


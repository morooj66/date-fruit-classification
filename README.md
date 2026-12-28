# 🌴 Date Fruit Classification

Classifying 9 Saudi date varieties from a photo, using a custom CNN and transfer learning in PyTorch.

## 1. Project Overview

**Developer:** Morooj Mohammed

This is my final project for the **Computer Vision for Developers** course at **SDAIA Academy**. The notebook template (structure, explanations, helper functions and most of the code) is course material provided by the instructor. My work was completing the `TODO` tasks, running the experiments and documenting the results.

The notebook covers an end-to-end image classification workflow: data exploration, augmentation, a CNN built from scratch, three ImageNet-pretrained models, fine-tuning, evaluation, speed/size comparison and ONNX export.

## 2. Problem Description

Date varieties can look very similar, and telling them apart by hand requires experience. The goal is a system that takes **one photo of a date fruit** and outputs **the predicted variety and a confidence score**. This is single-label image classification with 9 classes.

Possible uses include a mobile app that helps shoppers identify a variety, or an aid for sorting and quality-control stations. Real use would need more testing on photos taken outside controlled conditions.

## 3. Dataset & Model Used

### Dataset

[Date Fruit Image Dataset in Controlled Environment](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment) by **Wadha S. N. Alhamdan**, licensed **CC BY 4.0** (as listed on Kaggle).

- 1,658 JPG images, about 3 GB to download
- 9 varieties: Ajwa, Galaxy, Medjool, Meneifi, Nabtat Ali, Rutab, Shaishe, Sokari, Sugaey
- Photographed in a controlled lighting setup
- Split: 70% train / 15% validation / 15% test, stratified, `random_state=42`

The dataset is not included in this repository; the notebook downloads it with `kagglehub`.

Related paper: Alhamdan, W. S. N. & Howe, J. M., [*Classification of Date Fruits in a Controlled Environment Using Convolutional Neural Networks*](https://link.springer.com/chapter/10.1007%2F978-3-030-69717-4_16).

### Preprocessing and augmentation

- All images: resize to 256×256, crop to 224×224, normalize with ImageNet mean and std
- Training only: random crop, horizontal flip, rotation (±15°), brightness jitter (0.3)
- Class imbalance: class-weighted cross-entropy (used in the fine-tuning step)

### Models

Pretrained models use torchvision's ImageNet weights.

| Model | Training strategy | Optimizer / learning rate | Epochs |
|---|---|---|---|
| Custom CNN (3 conv blocks) | From scratch | Adam, 0.001 | 5 |
| ResNet18 | Frozen backbone, new final layer | Adam, 0.001 | 5 |
| MobileNetV3-Small | Frozen backbone, new final layer | Adam, 0.001 | 5 |
| EfficientNet-B0 | Frozen backbone, new final layer | Adam, 0.001 | 5 |
| ResNet18 fine-tuned | `layer4` and final layer unfrozen, weighted loss | Adam, 0.0001 | 5 |

Batch size is 32. For each model, the weights from the epoch with the highest validation accuracy are kept.

## 4. Workflow / Architecture

```mermaid
flowchart LR
    A[Kaggle dataset] --> B[Stratified split<br/>70 / 15 / 15]
    B --> C[Transforms and augmentation]
    C --> D[Train 5 model variants]
    D --> E[Test-set evaluation<br/>metrics and confusion matrix]
    E --> F[Compare accuracy,<br/>inference time and size]
    F --> G[Export best model to ONNX]
```

## 5. Results & Evaluation

Results from a Google Colab run on a T4 GPU, evaluated on 249 test images. Precision, Recall and F1 are macro averages.

| Model | Accuracy | Precision | Recall | Macro F1 | Time per photo (ms) | Size (MB) |
|---|---|---|---|---|---|---|
| **ResNet18 (fine-tuned)** | **0.984** | **0.989** | **0.983** | **0.986** | 2.26 | 42.65 |
| EfficientNet-B0 (frozen) | 0.916 | 0.921 | 0.914 | 0.914 | 8.12 | 15.33 |
| ResNet18 (frozen) | 0.867 | 0.898 | 0.864 | 0.867 | 2.96 | 42.65 |
| MobileNetV3-Small (frozen) | 0.843 | 0.898 | 0.839 | 0.853 | 5.46 | 5.83 |
| Custom CNN | 0.434 | 0.318 | 0.410 | 0.309 | 0.75 | 0.36 |

Times are GPU measurements from a single run and vary between runs (the two ResNet18 variants share one architecture). They do not predict phone speed.

- Fine-tuning improved ResNet18 from 0.867 to 0.984 accuracy. The fine-tuned model also used class weights, so the gain cannot be attributed to unfreezing alone.
- The custom CNN reached only 32.8% training accuracy after 5 epochs, which indicates underfitting.

![Model comparison](results/model_comparison.png)

![Fine-tuned ResNet18 training curves](results/finetuned_training_curves.png)

### Successful and failed predictions

Successful predictions on test images (8 random samples, all correct):

![Test predictions](results/test_predictions.png)

The best model misclassified 4 of the 249 test images:

| Real variety | Predicted as | Images |
|---|---|---|
| Galaxy | Meneifi | 1 |
| Galaxy | Sokari | 1 |
| Shaishe | Sokari | 1 |
| Sugaey | Meneifi | 1 |

![Failed predictions](results/wrong_predictions.png)

Three of the four errors had low confidence (53%, 56% and 67%). The Sugaey image predicted as Meneifi was wrong with 93% confidence.

Test images shown in this section come from the [Date Fruit Image Dataset in Controlled Environment](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment) by Wadha S. N. Alhamdan, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were resized and labelled with the model's predictions.

### Error analysis

![Confusion matrix](results/confusion_matrix.png)

No pair of varieties was confused more than once. Galaxy had the most errors (2 of 28). In the sample images, Galaxy and Meneifi share a reddish-brown wrinkled skin, and Shaishe, Sokari and Sugaey have similar golden-brown colours. This is a possible cause, not a proven one.

Three personal photos were also tried. The model answered Ajwa (98%), Sokari (78%) and Medjool (56%). Their true varieties were not verified, and they show several dates each, unlike the single-date training images.

The class name "Galaxy" is taken from the dataset's folder name. The dataset description does not explain the name.

### Evaluation limitations

- The notebook picks the best model by its **test** Macro F1, so the winning score is likely somewhat optimistic. Selecting on the validation set would avoid this.
- All dataset images come from one controlled setup, so performance on everyday phone photos may be much lower.
- In the "frozen" models, BatchNorm running statistics still update during training, because the model is in `train()` mode.
- The split is random per image. If the dataset contains several photos of the same fruit, they could land in both train and test (not verified).

## 6. Technologies Used

Python, PyTorch, torchvision, scikit-learn, NumPy, pandas, Matplotlib, seaborn, Pillow, KaggleHub, ONNX, ONNX Runtime, OpenCV, Google Colab.

### Using the model in an application

The notebook exports the best model to **ONNX** and checks its prediction against PyTorch on a test photo. An application would load the `.onnx` file with ONNX Runtime, apply the same resize, crop and normalization, and apply softmax to the output scores. Step 18 also provides an optional live webcam demo that runs locally.

## 7. How to Run the Project

### Google Colab (recommended)

1. Upload `Date_Fruit_Final_Project.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**. The dataset download is about 3 GB.
4. At Step 17B the notebook waits for you to upload your own date photos (or cancel the upload).
5. Step 18 needs a webcam and is meant to run on your own computer. In Colab it cannot open a camera.
6. If the download asks for authentication, run `kagglehub.login()` in a new cell and retry.

### Local

```bash
pip install -r requirements.txt
jupyter notebook Date_Fruit_Final_Project.ipynb
```

Change `KAGGLEHUB_CACHE` in Step 2 from `/content/data` to `./data`. Jupyter itself must be installed separately (`pip install notebook`).

## 8. Future Improvements

- Choose the best model using the validation set, and keep the test set for the final score only
- Collect phone photos with varied backgrounds and lighting, and evaluate on them
- Group photos of the same fruit before splitting, if such duplicates exist
- Try fine-tuning EfficientNet-B0 and MobileNetV3, or unfreezing more ResNet18 layers
- Train for more epochs with a learning-rate scheduler and early stopping
- Add an "unknown / not a date" rejection option

## 9. SDAIA Academy GitHub Repository Link

https://github.com/SDAIAAcademy

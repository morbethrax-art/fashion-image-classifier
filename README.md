---
title: Fashion Image Classifier
emoji: 👕
sdk: gradio
app_file: app.py
---
# Fashion Image Classifier: CNN From Scratch in PyTorch

A convolutional neural network trained from scratch on **Fashion-MNIST** (60,000 training and 10,000 test images of clothing, 10 classes), plus a web app that classifies your own photos.

## Results
| | |
|---|---|
| **Test accuracy** | **92.0%** (10,000 unseen images) |
| Best validation accuracy | 92.9% |
| Parameters | 468k |
| Training | 8 epochs on a 2-core CPU, ~45 min |

Easiest classes: Trouser, Bag, Sneaker (98%). Hardest: **Shirt (73%)**, mostly confused with T-shirt, Coat and Pullover. Those are visually similar at 28×28, even for humans (see `reports/mistakes.png`).

![Confusion matrix](reports/confusion_matrix.png)

## Model & training
- 2 conv blocks: (Conv 3×3 → BatchNorm → ReLU) ×2 → MaxPool → Dropout, at 32 then 64 channels, followed by Linear 3136→128 → Dropout → Linear 128→10
- Augmentation: random horizontal flips + ±2 px shifts
- AdamW + OneCycle learning-rate schedule, label smoothing 0.05
- 5,000-image validation split; the best epoch's weights are kept
- Outputs: confusion matrix, training curves, gallery of misclassified images

## App
`app.py` preprocesses any photo to match the training data: grayscale, invert light backgrounds, crop to the item, centre, 28×28. It shows the top-3 predictions **and what the model actually sees**.

## Run
```bash
pip install -r requirements.txt
python train.py     # optional: retrain (data/ already included)
python app.py
```

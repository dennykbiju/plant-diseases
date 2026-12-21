# Plant Leaf Disease Classification (DL-02)

**Educational use only. Not a substitute for advice from an agricultural expert.**

## Problem and objectives
Classify leaf photos into the healthy and diseased categories available in PlantVillage, to
show how image models could support early crop-disease checks. Objectives: leakage-aware
data splitting, two neural networks compared fairly, honest error analysis, a working demo.

## Dataset
PlantVillage (Kaggle copy by emmarex). See `data/README.md`.

## Stack, architecture and workflow
Python, PyTorch (training), NumPy and Pillow (demo), scikit-learn, Matplotlib.

images -> resize -> group near-identical photos (any flip or rotation, same class) -> grouped
stratified train/validation/test split -> train two CNNs from scratch -> pick by validation
-> one test evaluation, error analysis, robustness checks -> export to NumPy -> web demo

## Configuration
No API keys or secrets are needed. `.env.example` is included for completeness and is empty of real values.

## Run
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m pytest
    python -m src.train --data data/PlantVillage
    python -m src.diagnose
    python -m src.report --name "Your Name" --repo https://github.com/you/repo
    python app.py        # the demo needs only requirements-demo.txt

Training needs PyTorch, which has no recent build for Intel Macs; use Linux, Windows,
Apple Silicon or Google Colab. The demo and the saved model (`results/model.npz`) run anywhere.

## Results
20,624 images, 15 classes; split 14,730 / 2,947 / 2,947
(train / validation / test). Model chosen on validation macro-F1: **resnet**.

| Model | Parameters | Validation acc. | Test acc. | Test macro-F1 |
|---|---|---|---|---|
| plain | 99,615 | 0.959 | 0.947 | 0.937 |
| resnet | 693,447 | 0.982 | 0.980 | 0.977 |

Robustness of the selected model on the test set (images altered after the fact):

| Change | Accuracy | Macro-F1 |
|---|---|---|
| darker (x0.6) | 0.931 | 0.931 |
| brighter (x1.4) | 0.942 | 0.940 |
| gaussian noise | 0.270 | 0.241 |
| blurred | 0.630 | 0.541 |

With the confidence cut-off 0.56 (chosen on validation data) the demo answers 96.4% of test images
and is right on 98.9% of those. Only 34% of made-up non-leaf
images (noise, plain colours) were rejected, so the demo can be fooled by non-leaf pictures.

![Learning curves](results/learning_curves.png)
![Confusion matrix](results/confusion_matrix.png)
![Demo](results/app_screenshot.png)

## Limitations
- Trained from scratch for 12 epochs; no pretrained weights were available in the build environment.
- Fragile to noise and blur (see Results); not tested on field photos.
- Near-duplicate grouping catches near-identical photos only, not the same leaf from another angle.
- PlantVillage photos are lab-style (one leaf, plain background). Field photos will differ.
- Only the classes in the dataset are supported; the demo says "not sure" below a
  confidence cut-off chosen on validation data.

## Future work
Pretrained weights if available, field-photo testing, a re-check for same-leaf leakage with a stronger duplicate test, calibration of the "not sure" cut-off.

## References
- Hughes, D. P., & Salathe, M. (2015). An open access repository of images on plant health to
  enable the development of mobile disease diagnostics. arXiv:1511.08060.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Paszke, A. et al. (2019). PyTorch. NeurIPS.

## Acknowledgements
Built for the Bleep Education internship. Code was written with the help of an AI assistant (Claude); the author is responsible for understanding and defending it.

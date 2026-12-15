# Chest X-ray Auto-Rotation

A learning-oriented computer-vision prototype that classifies **synthetically applied 90-degree rotations** in chest X-ray images and applies the inverse rotation when the model's confidence meets a configurable threshold.

The project uses a pretrained **ResNet18** model, PyTorch, and a Gradio interface. Rotation labels are generated automatically by rotating source images, so the training task is self-supervised: the applied transformation provides the label.

> **Important:** This project does not demonstrate clinically validated detection of naturally misoriented X-rays. The reported metrics measure recognition of synthetic rotations applied to source images that were treated as upright. It is an educational research prototype, not a medical device, diagnostic tool, or substitute for clinical review.

## Demo

The Gradio app accepts a chest X-ray image and returns:

- Predicted synthetic rotation: 0°, 90°, 180°, or 270°.
- Maximum softmax confidence.
- The inverse-rotated image when confidence is at least the configured threshold.
- A human-review message when confidence is below the threshold.

To run the app locally, place `best.pt` in the same directory as `app.py`, install the dependencies, and run:

```bash
pip install -r requirements.txt
python app.py
```

The app selects CUDA when available and otherwise runs on CPU. The Gradio share URL created in Kaggle is temporary and is not a permanent deployment.

## Project workflow

```mermaid
flowchart TD
    A[Source chest X-ray] --> B[Grayscale, resize to 224 x 224, contrast scaling]
    B --> C[Random k x 90-degree rotation]
    C --> D[ImageNet normalization and 3-channel input]
    D --> E[ImageNet-pretrained ResNet18]
    E --> F[Four-class rotation prediction]
    F --> G{Max softmax confidence >= 0.99?}
    G -->|Yes| H[Apply inverse rotation]
    G -->|No| I[Leave image unchanged; request human review]
```

## Datasets

### Primary dataset: Chest X-Ray Images (Pneumonia)

- Kaggle: [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- The notebook found **5,856 usable image files** after filtering non-image and macOS metadata files.
- The source dataset contains `NORMAL` and `PNEUMONIA` folders. Disease labels are not used as model targets in this project; the target is the synthetic rotation applied to each image.
- The source collection is described in the associated publication as pediatric chest X-rays. This limits how broadly results should be generalized.

### External dataset: Chest X-ray Dataset for Tuberculosis Segmentation

- Kaggle: [iamtapendu/chest-x-ray-lungs-segmentation](https://www.kaggle.com/datasets/iamtapendu/chest-x-ray-lungs-segmentation)
- The attached Kaggle version contained **704 original X-rays** in `image/` and **704 corresponding masks** in `mask/`.
- Only the original images were used for external evaluation; segmentation masks were excluded.
- The model was evaluated on the external images without retraining or fine-tuning.

**Data handling and attribution:** The raw X-rays and masks are not included in this repository. Download them from their source pages and review the current dataset licenses, attribution requirements, and usage terms before use or redistribution. The primary dataset is commonly associated with a CC BY 4.0 release; confirm the applicable terms on the source page. Do not commit patient-identifiable or otherwise restricted medical data.

## Data preparation and splits

The project combined the usable images from the primary dataset's `train`, `test`, and `val` folders and then generated new group-disjoint splits. The source dataset's original test folder was therefore **not** retained as this project's final test set.

| Split | Images | NORMAL | PNEUMONIA |
|---|---:|---:|---:|
| Train | 4,086 | 1,096 | 2,990 |
| Validation | 879 | 272 | 607 |
| Test | 891 | 215 | 676 |
| **Total** | **5,856** | **1,583** | **4,273** |

Group keys were inferred from filenames (`person...` for pneumonia files and `IM-...` for normal files). The resulting split had zero filename-derived group overlap between train, validation, and test.

**Split limitation:** These are filename-derived patient/study proxies, not independently verified patient identifiers. The grouping assumption should be audited against source metadata before making a strong claim of patient-level independence.

## Method

1. Convert each image to grayscale.
2. Resize to 224 × 224 pixels.
3. Stretch contrast using the 1st and 99th intensity percentiles and scale pixel values to [0, 1].
4. Repeat the grayscale channel three times and apply ImageNet normalization for the pretrained ResNet18.
5. During training, choose `k` uniformly from `{0, 1, 2, 3}` and apply `torch.rot90(image, k)`. The class label is `k`, corresponding to 0°, 90°, 180°, or 270° in the rotation convention used by the code.
6. During validation and test evaluation, evaluate every source image at all four rotations.
7. Replace the ResNet18 final fully connected layer with a four-output classifier.

### Training configuration

| Setting | Value |
|---|---|
| Architecture | ResNet18 |
| Initialization | ImageNet pretrained weights |
| Input | 3 × 224 × 224 |
| Classes | 4 rotation classes |
| Epochs | 6 |
| Batch size | 64 |
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 1e-4 |
| Scheduler | CosineAnnealingLR |
| Precision | CUDA automatic mixed precision when available |
| Loss | CrossEntropyLoss |

## Results

All metrics below are from the recorded notebook run. Validation/test examples are synthetic rotations of the source images.

### Internal held-out test set

Each of the 891 test images was evaluated at four rotations, giving 3,564 predictions.

| Metric | Result |
|---|---:|
| Test predictions | 3,564 |
| Correct predictions | 3,564 |
| Incorrect predictions | 0 |
| Accuracy | **100.00%** |

Confusion matrix (rows = actual rotation, columns = predicted rotation; order 0°, 90°, 180°, 270°):

```text
[[891,   0,   0,   0],
 [  0, 891,   0,   0],
 [  0,   0, 891,   0],
 [  0,   0,   0, 891]]
```

### External dataset

Each of the 704 external images was evaluated at four rotations, giving 2,816 predictions. No retraining or fine-tuning was performed on this dataset.

| Metric | Result |
|---|---:|
| External predictions | 2,816 |
| Correct predictions | 2,805 |
| Incorrect predictions | 11 |
| Accuracy | **99.61%** |

Confusion matrix (same class order):

```text
[[704,   0,   0,   0],
 [  0, 704,   0,   0],
 [  4,   0, 700,   0],
 [  7,   0,   0, 697]]
```

All 11 external errors were predictions of 0° for images synthetically rotated by 180° (4 cases) or 270° (7 cases). Visual inspection of failures showed substantial black padding/borders and embedded text/markers in some images. These are possible shortcut cues, not confirmed causes; a controlled ablation would be needed to establish causality.

### Confidence-based safe-fail experiment

A threshold of **0.99** was selected using validation predictions. On validation, the threshold retained 99.74% of predictions with 100% accuracy among accepted examples.

Applied to the external predictions:

| Metric | Result |
|---|---:|
| Threshold | 0.99 |
| Accepted automatically | 2,368 / 2,816 (84.09%) |
| Accuracy among accepted | 100.00% |
| Incorrect predictions accepted | 0 |
| Sent for human review | 448 |
| Incorrect predictions rejected | 11 |
| Correct predictions also rejected | 437 |

This is a retrospective result on one external evaluation set, not a guarantee of safety. Softmax confidence is not necessarily calibrated, and the threshold has not been clinically validated. The substantial number of correct predictions sent for review illustrates the coverage trade-off.

### Gradio smoke test

A manually generated 90° rotated sample was uploaded to the Gradio interface. The recorded run predicted 90°, reported 99.99% confidence, and displayed the inverse-rotated image. This is a single synthetic smoke test, not a real-world clinical validation.

## Limitations and next steps

- **Synthetic task:** The labels encode rotations applied by the notebook. The experiment does not establish the ability to identify naturally misoriented clinical images.
- **Upright-source assumption:** Source images were treated as upright; their native orientation was not independently adjudicated by radiologists or metadata.
- **Discrete rotations only:** The model predicts only four right-angle classes. It does not handle small arbitrary angles, mirroring, cropping, or other image corrections.
- **Potential shortcut learning:** Borders, padding, embedded annotations, and acquisition markers may influence predictions. The external failure examples motivate further controlled tests.
- **Filename-derived grouping:** The group split uses filename conventions as patient/study proxies and is not verified against patient metadata.
- **Confidence calibration:** The 0.99 softmax threshold is heuristic. It needs calibration and prospective evaluation on a representative dataset before any safety interpretation.
- **Domain coverage:** The project uses a limited number of public datasets and is not validated across hospitals, scanners, protocols, or patient populations.
- **No clinical use:** The application is a learning prototype only. It must not be used for diagnosis, triage, or clinical workflow decisions.

Recommended next experiments:

1. Audit source orientation using acquisition metadata and expert review.
2. Run marker/border ablations (e.g. mask borders, remove text overlays where appropriate) to test shortcut hypotheses.
3. Evaluate on additional independent datasets and scanner/site splits.
4. Calibrate confidence on a dedicated calibration set and report coverage-risk curves.
5. Test naturally misoriented images with independently verified orientation labels.

## Repository structure

```text
chest-xray-auto-rotation/
├── app.py
├── best.pt                 # Download separately; large model weights
├── requirements.txt
├── notebook.ipynb
├── README.md
├── checkpoints/
│   └── latest_checkpoint.pth  # Optional training recovery checkpoint
└── results/
    ├── test_confusion_matrix.csv
    ├── test_confusion_matrix.png
    ├── test_metrics.json
    ├── external_confusion_matrix.csv
    ├── external_confusion_matrix.png
    ├── external_metrics.json
    ├── external_failures.png
    └── safe_fail_metrics.json
```

Do not commit the raw datasets. Consider using Git LFS or a release asset for `best.pt` if you decide to publish model weights; check repository size limits and the dataset/model redistribution terms first.

## Run locally

1. Download the repository and obtain `best.pt` from the project's release or your own backup.
2. Put `best.pt` beside `app.py`.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch:

   ```bash
   python app.py
   ```

The app runs locally by default. The Kaggle Gradio share link is temporary and should not be treated as a production deployment.

## References

- Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). *Identifying medical diagnoses and treatable diseases by image-based deep learning*. Cell, 172(5), 1122–1131.e9. [https://doi.org/10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010)
- Primary dataset: [Chest X-Ray Images (Pneumonia), Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- External dataset: [Chest X-ray Dataset for Tuberculosis Segmentation, Kaggle](https://www.kaggle.com/datasets/iamtapendu/chest-x-ray-lungs-segmentation)

## Disclaimer

This repository documents an educational computer-vision experiment. It is not a medical device, has not undergone clinical validation, and must not be used to make or influence patient-care decisions.

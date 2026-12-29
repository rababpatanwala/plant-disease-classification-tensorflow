# Potato and Corn Leaf Disease Classification with TensorFlow

**Rubab Patanwala** | Northeastern University | ALY 6140, Winter 2024  
**Project type:** Master's coursework capstone (not a publication)

## Overview

This project explores image-based classification of potato and corn leaf diseases using convolutional neural networks (CNNs). Separate models classify leaf images into disease and healthy categories. The original capstone used TensorFlow/Keras, exploratory image visualization, resizing, normalization, image augmentation, convolution and max-pooling layers, and multiclass classification with a softmax output.

## Datasets

The original notebook reported the following local datasets:

| Crop | Images reported | Classes |
|---|---:|---|
| Potato | 2,152 | Early blight, healthy, late blight |
| Corn | 3,852 | Common rust, gray leaf spot, healthy, northern leaf blight |

The exact dataset source versions and redistribution licenses have not been verified. Images, trained weights and third-party artwork are not bundled.

## Historical results (original saved outputs)

| Crop | Original reported test accuracy | Reported test loss |
|---|---:|---:|
| Potato | 91.02% | 0.2913 |
| Corn | 97.12% | 0.0794 |

These figures are transcribed from the saved notebook outputs, not independently reproduced or validated. The original dataset pipeline shuffled before partitioning, which can allow overlapping subsets on independent iterations; therefore the scores should not be treated as reliable held-out performance. The original corn class-name assignment and prediction helper also contain errors. There has been no field validation, and no claims are made about deployment or real-world diagnostic reliability.

## Files

- `original_capstone.ipynb`: coursework record with original code and text outputs, plus a limitations notice. Embedded image outputs and an external decorative image were removed for public sharing. Some saved outputs do not match the current saved code, demonstrating why a clean rerun matters.
- `leaf_disease_classification.ipynb`: portfolio revision, prepared with AI-assisted code improvements. Uses stratified file-level partitions with an explicit seed, checks that file paths do not overlap, derives class labels from each crop, and evaluates each model independently. Includes confusion matrices, classification reports and learning curves. It has been syntax-checked but **not trained or executed** with the original datasets; no new scores are claimed.
- `requirements.txt`: suggested Python dependencies (not a tested lockfile).

## Reproduce the revised workflow

Use Python 3.10 in an isolated virtual environment. Install the dependencies:

```bash
python -m pip install -r requirements.txt
jupyter notebook leaf_disease_classification.ipynb
```

Place the original datasets (or a properly licensed equivalent, explicitly documented) in the repository's local working directory:

```
PlantVillage/
  Potato___Early_Blight/
  Potato___Healthy/
  Potato___Late_Blight/
CornDisease/
  Corn___Common_Rust/
  Corn___Gray_Leaf_Spot/
  Corn___Healthy/
  Corn___Northern_Leaf_Blight/
```

Run the revised notebook sequentially. Verify dataset provenance, exact folder names, image counts and licenses first. A path-disjoint split is not sufficient to exclude duplicate/near-duplicate images; check content-level duplicates and group related specimens before drawing conclusions. Training time depends on hardware. The revised notebook intentionally does not include precomputed results.

## Further work

- Verify dataset provenance and license; check duplicate images and class imbalance.
- Repeat runs with multiple seeds and report uncertainty.
- Compare against a simple baseline and transfer-learning approach.
- Assess robustness on images taken under different field conditions.

## Contact

[Academic website](https://rababpatanwala.github.io/) · [GitHub profile](https://github.com/rababpatanwala)

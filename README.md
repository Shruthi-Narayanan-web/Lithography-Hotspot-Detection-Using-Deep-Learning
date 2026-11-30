# Lithography-Hotspot-Detection-Using-Deep-Learning


![Domain](https://img.shields.io/badge/Domain-VLSI%20Design%20Automation-blue)
![Technology](https://img.shields.io/badge/Technology-Deep%20Learning-orange)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red)
![Status](https://img.shields.io/badge/Status-Research%20Project-yellow)

## Overview

Lithography hotspot detection is an important step in semiconductor manufacturing and Design for Manufacturability (DFM). Certain IC layout patterns may satisfy conventional design rules but can still produce printing defects during optical lithography, resulting in issues such as bridging, pinching, and line-end shortening.

Traditional hotspot detection methods rely on computationally expensive lithography simulations, making large-scale layout verification time-consuming.

This project explores a deep-learning-based approach to classify IC layout clips as **hotspots or non-hotspots**, using the ICCAD lithography benchmark (ICCAD1–ICCAD5).

A baseline Convolutional Neural Network (CNN) is developed and enhanced using a Convolutional Block Attention Module (CBAM) and conditional Generative Adversarial Network (cGAN)-based data augmentation to investigate improvements in hotspot detection and class imbalance handling.

## Objectives

- Develop a CNN-based binary classifier for lithography hotspot detection.
- Investigate the effect of CBAM attention on feature extraction and classification performance.
- Explore cGAN-based synthetic hotspot generation to address class imbalance.
- Compare different model configurations using accuracy, precision, recall, F1-score, False Alarm Rate (FAR), and ROC-AUC.
- Study the trade-off between detecting more hotspots and minimizing false alarms.

## Dataset

The project uses the **ICCAD Lithography Hotspot Benchmark**, consisting of five datasets:

- ICCAD1
- ICCAD2
- ICCAD3
- ICCAD4
- ICCAD5

The benchmark contains IC layout clips belonging to two classes:

| Class | Description |
|---|---|
| 0 | Non-hotspot |
| 1 | Hotspot |

**Input specifications:**

- Image dimensions: 128 × 128 pixels
- Channels: 1 (grayscale)
- Input format: Binary / grayscale layout images
- Classification: Binary classification

The original benchmark contains highly imbalanced classes, with non-hotspot samples significantly outnumbering hotspot samples.

The official training and test partitions were used to separate model training from evaluation.

*Note: The benchmark dataset is not included in this repository at present.*

## Methodology

The project investigates three main components.

### 1. Baseline Convolutional Neural Network (CNN)

A custom CNN is used to extract spatial features from IC layout images.

The architecture consists of:

- Four convolutional feature-extraction blocks.
- ReLU activation functions.
- Batch Normalization.
- Max Pooling layers.
- Fully connected classification layers.
- Dropout and a two-class Softmax output.

The baseline architecture contains approximately **1,073,768 trainable parameters**.

### 2. Convolutional Block Attention Module (CBAM)

CBAM is incorporated to improve the network's ability to identify important features in IC layout patterns.

It operates through two sequential attention mechanisms:

- **Channel Attention:** Identifies the most informative feature channels.
- **Spatial Attention:** Identifies important spatial regions within the feature maps.

CBAM is applied after the convolutional and pooling stages, allowing the network to focus on layout geometries that may indicate lithography hotspots.

### 3. Conditional Generative Adversarial Network (cGAN)

A conditional GAN is investigated to generate additional synthetic hotspot samples.

It consists of:

- **Generator:** Produces synthetic hotspot layout clips using random noise and class information.
- **Discriminator:** Distinguishes real hotspot clips from generated samples.

The generated samples undergo visual and geometric quality checks before being added to the training set.

This approach aims to increase the representation of the minority hotspot class without modifying the validation or test datasets.

*Note: Synthetic samples were not verified using lithography simulation, which is an acknowledged limitation of the approach.*

## Experimental Configurations

Five configurations were described in the experimental methodology:

| Configuration | Model | Augmentation |
|---|---|---|
| B1 | Baseline CNN | Flips + Rotation |
| B2 | Class-weighted CNN | Flips + Rotation |
| M1 | CNN + CBAM | Flips + Rotation |
| M2 | CNN + cGAN augmentation | Flips + Rotation + cGAN |
| M3 | CNN + CBAM | Flips + Rotation + cGAN |

Class-weighted cross-entropy loss was used to penalize misclassification of minority-class hotspot samples.

## Training Configuration

| Parameter | Value |
|---|---|
| Input size | 128 × 128 × 1 |
| Batch size | 32 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Epochs | 30 |
| Loss function | Weighted Cross-Entropy |
| Learning rate scheduler | ReduceLROnPlateau |
| Random seed | 42 |

## Technologies and Libraries

- **Python** – Model development and experimentation
- **PyTorch** – CNN, CBAM and GAN implementation
- **NumPy** – Numerical computations
- **Pandas** – Dataset and experimental result handling
- **Pillow (PIL)** – Image processing
- **Scikit-learn** – Model evaluation and classification metrics
- **Matplotlib / Seaborn** – Data visualization

## Results and Performance Analysis

The experiments investigated how attention-based feature extraction and synthetic data augmentation affect hotspot detection.

### Combined-dataset comparison

The following results are reported for the combined ICCAD1–ICCAD5 experiment:

| Model | Accuracy | Precision | Hotspot Recall | F1-score | FAR |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 80.33% | 73.58% | 94.67% | 82.80% | 34.00% |
| Class-weighted CNN | 76.33% | Not reported | 94.67% | Not reported | 42.00% |
| CNN + CBAM | **85.67%** | **82.04%** | 91.33% | **86.44%** | **20.00%** |
| CNN + cGAN | 82.33% | Not reported | 93.33% | Not reported | 28.67% |
| CNN + CBAM + cGAN | 80.00% | Not reported | **98.00%** | Not reported | 38.00% |

### Key Findings

- CBAM achieved the highest accuracy (85.67%), precision (82.04%) and F1-score (86.44%) in the combined-dataset comparison.
- CBAM reduced the False Alarm Rate from 34.00% to 20.00% compared with the baseline CNN.
- Combining CBAM with cGAN augmentation achieved the highest hotspot recall of 98.00%.
- The combined CBAM+cGAN configuration also increased the False Alarm Rate to 38.00%, demonstrating the trade-off between hotspot detection and false positives.

A separate baseline evaluation on a balanced test set of 1,000 samples reported:

- Accuracy: 93.90%
- Precision: 95.26%
- Recall: 92.40%
- F1-score: 93.81%
- False Alarm Rate: 4.60%
- ROC-AUC: 0.8719

**Note:** The separate balanced-test baseline results and the combined-dataset comparison use different evaluation setups and should not be directly compared.

## Limitations

- Classification is performed at individual layout-clip level rather than full-chip hotspot localization.
- The study is limited to the ICCAD benchmark datasets and does not establish generalization to other technology nodes.
- cGAN-generated samples are not verified through lithography simulation.
- Geometric augmentation assumes approximate symmetry in the lithography process.
- Repeated-seed statistical analysis was not performed.

## Future Scope

Potential extensions to this project include:

1. Integrating lithography simulation or design-rule checks to validate synthetic hotspot samples.
2. Extending clip-level classification to region-based detection and full-chip hotspot localization.
3. Investigating cross-dataset and cross-technology-node generalization.
4. Exploring lightweight CNN architectures and CNN-to-Transformer knowledge distillation.
5. Optimizing the model for integration into automated IC design verification workflows.

## Repository Structure

The repository will be organized as follows as the original implementation files and experimental artifacts are recovered:

```text
Lithography-Hotspot-Detection/
│
├── README.md
│
├── docs/
│   └── project_report.pdf
│
├── src/
│   ├── baseline_cnn.py
│   ├── cbam.py
│   ├── cgan.py
│   ├── preprocessing.py
│   └── evaluation.py
│
├── results/
│   ├── metrics.csv
│   ├── confusion_matrix.png
│   └── performance_comparison.png
│
├── notebooks/
│   └── experiments.ipynb
│
└── requirements.txt
```

*The structure above is a proposed organization. Files will be added as they become available.*

## References

The project builds upon research in deep-learning-based lithography hotspot detection, attention mechanisms, and generative augmentation.

Key references include:

1. S. Woo et al., "CBAM: Convolutional Block Attention Module," ECCV, 2018.
2. M. Mirza and S. Osindero, "Conditional Generative Adversarial Nets," 2014.
3. H. Yang et al., "Imbalance Aware Lithography Hotspot Detection: A Deep Learning Approach," 2017.
4. Y. Jiang et al., "Efficient Layout Hotspot Detection via Binarized Residual Neural Network Ensemble," IEEE TCAD, 2021.

See the project report for the complete bibliography.

## Project Information

**Project Title:** Lithography Hotspot Detection with Deep Learning

**Domain:** VLSI Design Automation / Semiconductor Manufacturing

**Course:** BECE309L

**Institution:** Vellore Institute of Technology (VIT)

**Contributors:**
- Jayavardhini V
- Shruthi Narayanan

---

*This repository documents an academic research project exploring deep-learning techniques for lithography hotspot detection and Design for Manufacturability.*

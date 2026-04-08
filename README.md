This `README.md` provides a comprehensive overview of your project, the technical methodology behind the custom loss functions, and instructions for reproducing the results on Kaggle or a local environment.

---

# Embryo Development Stage Classification

This project implements a deep learning pipeline to automate the classification of biological development stages in embryos. By treating the staging process as an **ordinal regression** problem rather than simple classification, the model learns to minimize biological distance errors, significantly improving performance on sequential stages.

## 🔬 Project Overview

Accurate embryo staging is critical in developmental biology. This repository explores the trade-offs between different CNN architectures (MobileNetV2, InceptionV3, VGG16, VGG19) and various loss functions designed to handle the sequential nature of embryonic growth.

### Key Features:
* **Architectural Benchmarking:** Comparison of four popular CNN backbones.
* **Custom Loss Functions:** Implementation of Cross-Entropy, Ordinal Distance, Earth Mover’s Distance (EMD), and a **Hybrid Ordinal Loss**.
* **Interpretability:** Grad-CAM visualizations to identify anatomical regions driving the model's decisions.
* **Hardware Efficiency:** Performance metrics including inference latency (ms) and parameter counts.
* **Robust Pipeline:** Automated streaming data extraction to bypass disk space constraints.

## 🛠️ Technical Methodology

### 1. The Ordinal Challenge
Standard Cross-Entropy loss ignores the relationship between classes. In embryo staging, misclassifying Stage 1 as Stage 2 is a "smaller" biological error than misclassifying it as Stage 15.

### 2. Hybrid Ordinal Loss
We define a composite loss function to optimize both classification accuracy and ordinal alignment:

$$L_{total} = \alpha L_{CE} + \beta L_{EMD} + \gamma L_{Dist}$$

* **$L_{CE}$**: Standard Cross-Entropy for hard-label accuracy.
* **$L_{EMD}$**: Earth Mover's Distance to penalize the probability mass distribution across the sequence.
* **$L_{Dist}$**: A weighted distance penalty based on the absolute difference between predicted and true stage indices.

### 3. Training Strategy
Training is conducted in two distinct phases to maximize feature extraction:
1.  **Warm-up (5 Epochs):** Backbone frozen; only the classification head is trained with a higher learning rate.
2.  **Fine-tuning (25 Epochs):** All layers unfrozen; the entire network is trained with a reduced learning rate ($LR/10$).

## 📁 Project Structure

```text
/kaggle/working/embryo_project/
├── checkpoints/          # Best and latest model weights (.pt)
├── results/              # Training logs and history (.json)
├── plots/                # Confusion matrices, Grad-CAM, and benchmarks (.png)
└── embryo_dataset/       # (Extracted to /tmp during runtime)
```

## 🚀 Getting Started

### Prerequisites
* Python 3.10+
* PyTorch 2.x
* CUDA-enabled GPU (Tesla T4 or better recommended)

### Data Extraction
The project uses a streaming extraction method to handle the 11.7 GB Zenodo dataset without exceeding the 20 GB Kaggle disk quota. Files are streamed directly into the `/tmp` directory.

```python
# The notebook automatically handles this via:
stream_extract(DATA_URL, DATA_ROOT, label='images')
```

### Running the Pipeline
1.  Open `final.ipynb` in a Kaggle or Jupyter environment.
2.  Ensure GPU acceleration is enabled.
3.  Execute all cells sequentially. The "Smart Resume" logic will automatically pick up from the last saved checkpoint if the session is interrupted.

## 📊 Results Summary

The models are evaluated across three primary metrics:
* **Accuracy:** Percentage of exact stage matches.
* **F1 Macro:** Performance balance across all developmental stages.
* **MAE Stage:** Mean Absolute Error in terms of stage units (crucial for ordinal validation).

### Benchmarking Highlights
| Model | Params (M) | Latency (ms) | Top-1 Acc |
| :--- | :--- | :--- | :--- |
| MobileNetV2 | 2.2 | ~15ms | ... |
| InceptionV3 | 23.8 | ~45ms | ... |
| VGG16 | 138.4 | ~80ms | ... |

## 🧠 Model Interpretability
Using **Grad-CAM (Gradient-weighted Class Activation Mapping)**, we visualize the attention of the last convolutional layer. This confirms whether the model is focusing on relevant biological features (e.g., cell clusters, neural tubes) rather than image background noise.

---
*Created as part of the Embryo Staging Project. Dataset provided via Zenodo.*
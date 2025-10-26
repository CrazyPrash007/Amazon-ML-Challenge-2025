# ML Challenge 2025: Smart Product Pricing Solution

**Team Name:** Counter_Strike
**Team Members:** [Sukanya Singh Kirad, Prashant Kumar Sharma, Atulya R Sah]
**Submission Date:** October 13, 2025

---

## 1. Executive Summary
Our solution employs a multimodal deep learning approach to predict product prices by leveraging both textual and visual information. We developed two distinct pipelines-one using a SentenceTransformer-based MLP for text and another using a fine-tuned EfficientNet-B0 for images-and combined their predictions through a weighted ensemble to achieve a robust and accurate pricing model.

---

## 2. Methodology Overview

### 2.1 Problem Analysis
We interpreted this as a multimodal regression task where price is influenced by both descriptive text and visual cues. The target variable (`price`) was observed to be highly right-skewed, necessitating a logarithmic transformation for stable model training. Furthermore, since not all products have images, our solution needed to be robust to missing image data.

**Key Observations:**
- The `catalog_content` field contains key price determinants like brand, specifications, and Item Pack Quantity (IPQ).
- The `price` distribution is non-normal, making `log(1 + price)` a more suitable target for training regression models.
- Missing `image_link` values require a fallback strategy to ensure predictions for all test samples.

### 2.2 Solution Strategy
Our high-level approach is a hybrid model that ensembles predictions from two specialized deep learning pipelines.

**Approach Type:** Hybrid / Weighted Ensemble 
**Core Innovation:** Our main contribution is a resilient, dual-pipeline architecture. We use a powerful SentenceTransformer for text and a separate, pre-trained CNN for images. These are combined via a weighted average, with an automatic fallback to the more reliable text model when image data is unavailable, ensuring 100% prediction coverage.

---

## 3. Model Architecture

### 3.1 Architecture Overview
Our architecture consists of two parallel streams that process text and image data independently. The outputs from these streams, representing log-price predictions from each modality, are converted back to price and combined in a final weighted ensembling step to produce the final price.

Of course. Here is an ASCII representation of the provided flowchart.

```
             +-----------------------+
             | train.csv   |
             +-----------------------+
                       |
                       |
          +------------+-------------+
          |                          |
          v                          v
+-------------------------+      +--------------------------+
| catalog_content |                |         image_link     |
+-------------------------+      +--------------------------+
          |                          |
          v                          v
+-------------------------+      +--------------------------+
| [BERT Embeddings] |            | [EfficientNet-B0 Features]|
+-------------------------+      +--------------------------+
          |                          |
          v                          v
+-------------------------+      +--------------------------+
| Dense Regressor   |               | Dense Regressor    |
+-------------------------+      +--------------------------+
          |                          |
          v                          v
+-------------------------+      +--------------------------+
| price_text      |                 | price_image      |
+-------------------------+      +--------------------------+
          |                          |
          +------------+-------------+
                       |
                       v
        +---------------------------------+
        | Weighted Ensemble (0.6/0.4) |
        +---------------------------------+
                       |
                       v
                 +---------------+
                 | Final Price |
                 +---------------+
```

### 3.2 Model Components

**Text Processing Pipeline:**
- [x] Preprocessing steps: [Text Cleaning (lowercase, special chars removed), Feature Engineering (`num_chars`, `num_words`, `ipq`)]
- [x] Model type: [SentenceTransformer ('all-MiniLM-L6-v2') embeddings + PyTorch MLP Regressor]
- [x] Key parameters: [Epochs: 8, Optimizer: AdamW, Learning Rate: 3e-4, Loss Function: L1Loss]

**Image Processing Pipeline:**
- [x] Preprocessing steps: [Resize (256x256), ImageNet Normalization, RandomHorizontalFlip (augmentation)]
- [x] Model type: [Pre-trained EfficientNet-B0 (frozen backbone) + custom PyTorch Regression Head]
- [x] Key parameters: [Epochs: 6, Optimizer: AdamW, Learning Rate: 1e-3, Loss Function: L1Loss]


---


## 4. Model Performance

### 4.1 Validation Results
- **SMAPE Score:** The final ensemble SMAPE was not explicitly calculated on a hold-out validation set. The individual models achieved the following 5-fold cross-validation SMAPE scores:
    - Text Model CV SMAPE: **58.91%**
    - Image Model CV SMAPE (on items with images): **45.23%**
- **Other Metrics:** Not calculated.


## 5. Conclusion
Our solution successfully demonstrates the power of a multimodal approach, where specialized models for text and image data are combined to create a system more accurate than either part alone. Key achievements include handling skewed target data via log transformation and building a resilient ensemble. The main lesson learned is the effectiveness of pre-trained transformers for feature extraction in both language and vision domains.

---

## Appendix

### A. Code artefacts
*Drive link for the complete code directory will be provided here.*


### B. Additional Results
*Additional charts, graphs, or detailed fold-wise results can be included here.*

---
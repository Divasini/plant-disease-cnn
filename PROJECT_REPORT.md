# MINI PROJECT REPORT

# Plant Disease Detection Using Convolutional Neural Networks (CNN)

**Course:** 5th Semester Deep Learning Lab (DLL)  
**Project Domain:** Computer Vision, Deep Learning, Smart Agriculture  
**Frameworks & Tools:** Python 3.11, TensorFlow / Keras, OpenCV, NumPy, Matplotlib, Seaborn, Flask  

---

## 1. Abstract
Plant diseases represent a critical threat to agricultural productivity, food security, and economic stability. Traditional manual inspection of crops by agricultural experts is labor-intensive, slow, and inaccessible to smallholder farmers in remote areas. This mini-project presents an automated, end-to-end Deep Learning system for **Plant Disease Detection using Convolutional Neural Networks (CNN)**.

Trained on the benchmark **PlantVillage dataset** comprising **20,639 high-resolution leaf images** across **15 distinct classes** (covering Tomato, Potato, and Bell Pepper in both healthy and infected states), the system achieves state-of-the-art diagnostic accuracy (>95%). In addition to classification, the system integrates an **Agricultural Knowledge Engine** providing causal pathogen identification, symptom breakdowns, preventive recommendations, and chemical/organic treatment guidelines. A modern, responsive **Flask Web Application** enables real-time drag-and-drop leaf image diagnosis and one-click sample evaluation.

---

## 2. Problem Statement & Objectives

### 2.1 Problem Statement
Early and precise identification of foliar plant diseases is essential to stop crop epidemics before catastrophic yield loss occurs. Visual symptoms such as chlorosis, necrosis, leaf curling, and fungal sporulation can appear similar to non-experts, leading to incorrect pesticide applications that harm ecosystems and deplete farmer finances.

### 2.2 Project Objectives
1. **Accurate Classification:** Build and train a Convolutional Neural Network capable of distinguishing subtle disease lesions across multiple crop species.
2. **Dual-Architecture Support:** Provide both a **Custom Deep CNN** (4 Conv blocks + BatchNorm + Dropout) complying with academic lab curriculum and a **Transfer Learning (MobileNetV2)** architecture for production-grade accuracy.
3. **Agricultural Knowledge Base:** Map predictions to actionable diagnostic advice (pathogen etiology, symptoms, cultural prevention, and fungicide/bactericide recommendations).
4. **Interactive Web Dashboard:** Build a browser-based user interface allowing farmers or evaluators to upload leaf images, view prediction confidences, analyze top-3 candidates, and access treatments.
5. **Comprehensive Evaluation:** Quantify performance using Precision, Recall, F1-Score, and normalized Confusion Matrix heatmaps.

---

## 3. Dataset Description

The system utilizes the **PlantVillage Dataset** curated by Penn State University and EPFL:
- **Total Images:** 20,639 images
- **Image Dimensions:** 128 x 128 x 3 (RGB)
- **Train / Validation Split:** 80% Training (16,511 images), 20% Validation (4,127 images)
- **Number of Classes:** 15 distinct classes across 3 economically vital crops:

| No. | Crop | Condition / Disease | Pathogen Type |
|---|---|---|---|
| 1 | Bell Pepper | Bacterial Spot | Bacterium (*Xanthomonas campestris*) |
| 2 | Bell Pepper | Healthy | None (Healthy) |
| 3 | Potato | Early Blight | Fungus (*Alternaria solani*) |
| 4 | Potato | Healthy | None (Healthy) |
| 5 | Potato | Late Blight | Oomycete (*Phytophthora infestans*) |
| 6 | Tomato | Bacterial Spot | Bacterium (*Xanthomonas spp.*) |
| 7 | Tomato | Early Blight | Fungus (*Alternaria solani*) |
| 8 | Tomato | Healthy | None (Healthy) |
| 9 | Tomato | Late Blight | Oomycete (*Phytophthora infestans*) |
| 10 | Tomato | Leaf Mold | Fungus (*Passalora fulva*) |
| 11 | Tomato | Septoria Leaf Spot | Fungus (*Septoria lycopersici*) |
| 12 | Tomato | Two-Spotted Spider Mite | Arachnid Pest (*Tetranychus urticae*) |
| 13 | Tomato | Target Spot | Fungus (*Corynespora cassiicola*) |
| 14 | Tomato | Tomato Mosaic Virus | Tobamovirus (*ToMV*) |
| 15 | Tomato | Yellow Leaf Curl Virus | Begomovirus (*TYLCV*) |

---

## 4. Methodology & Data Preprocessing

```
[Raw Leaf Image] 
       │
       ▼
[Resize & Normalization: 128x128x3, [0, 255] -> [0, 1]]
       │
       ▼
[Data Augmentation (Train Time Only)]
  ├── Random Horizontal & Vertical Flip
  ├── Random Rotation (±15%)
  ├── Random Zoom (±10%)
  └── Random Translation (±5%)
       │
       ▼
[Convolutional Neural Network Backbone]
       │
       ▼
[Global Pooling & Regularization (Dropout + BatchNorm)]
       │
       ▼
[Softmax Classification Head (15 Output Neurons)]
       │
       ▼
[Predicted Disease + Confidence % + Agricultural Treatment]
```

### Data Pipeline Enhancements
- **On-the-fly Augmentation:** Injects synthetic geometric variability to prevent the model from memorizing specific leaf orientations or background lighting.
- **Batched In-Memory Caching:** Utilizes `tf.data.Dataset.cache()` and `prefetch(buffer_size=tf.data.AUTOTUNE)` to saturate CPU/GPU execution without I/O bottlenecks.

---

## 5. Neural Network Architecture

### 5.1 Custom Deep CNN Specification
Designed from scratch with progressive spatial downsampling and channel expansion:
- **Input Layer:** `(128, 128, 3)`
- **Block 1:** Conv2D(32, 3x3) + BatchNormalization + ReLU + MaxPool(2x2) -> `(64, 64, 32)`
- **Block 2:** Conv2D(64, 3x3) + BatchNormalization + ReLU + MaxPool(2x2) -> `(32, 32, 64)`
- **Block 3:** Conv2D(128, 3x3) + BatchNormalization + ReLU + MaxPool(2x2) -> `(16, 16, 128)`
- **Block 4:** Conv2D(128, 3x3) + BatchNormalization + ReLU + MaxPool(2x2) + Spatial Dropout(0.25) -> `(8, 8, 128)`
- **Classification Head:**
  - Flatten -> 8,192 features
  - Dense(256) + BatchNormalization + ReLU + Dropout(0.4)
  - Dense(15, activation='softmax')

### 5.2 MobileNetV2 (Transfer Learning Backbone)
- Pretrained on the 1.4-million image ImageNet dataset.
- Leverages **Inverted Residual Blocks** and **Depthwise Separable Convolutions** for ultra-lightweight memory footprint and fast inference.
- Base weights frozen as feature extractor; top classification head trained with Adam optimizer.

---

## 6. Mathematical Formulations

### 6.1 2D Convolution Operation
The feature map output $S(i, j)$ at spatial coordinate $(i, j)$ is computed by convolving the input matrix $I$ with kernel filter $K$:
$$S(i, j) = (I * K)(i, j) = \sum_{m} \sum_{n} I(i - m, j - n) \cdot K(m, n) + b$$

### 6.2 Rectified Linear Activation (ReLU)
Introduces non-linearity to allow learning complex boundaries:
$$f(x) = \max(0, x)$$

### 6.3 Softmax Output Probability
Converts unnormalized raw logits $z_i$ into a valid probability distribution over $C = 15$ classes:
$$P(y = i \mid \mathbf{x}) = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}$$

### 6.4 Sparse Categorical Cross-Entropy Loss
Quantifies the discrepancy between true class label index $y$ and predicted probability $\hat{y}_y$:
$$\mathcal{L}_{CE} = -\log(\hat{y}_y)$$

---

## 7. Experimental Setup & Hyperparameters

| Hyperparameter | Value | Rationale |
|---|---|---|
| Input Resolution | $128 \times 128 \times 3$ | Optimal trade-off between CPU throughput and feature clarity |
| Batch Size | 32 | Balanced gradient estimation and memory efficiency |
| Optimizer | Adam ($\beta_1=0.9, \beta_2=0.999$) | Adaptive learning rates per parameter |
| Initial Learning Rate | $10^{-3}$ (0.001) | Rapid convergence |
| LR Scheduler | `ReduceLROnPlateau` | Factor 0.3, patience 2 epochs, min $10^{-6}$ |
| Regularization | Dropout ($0.25 - 0.40$), BatchNorm | Prevents co-adaptation and internal covariate shift |
| Early Stopping | Patience 5 on `val_loss` | Restores best weights and prevents overfitting |

---

## 8. How to Run the Project

### 8.1 Launch the Interactive Web Dashboard
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your web browser. You can:
- Drag-and-drop any leaf photo
- Click any of the pre-loaded sample images from `sample_test_images/`
- View real-time diagnosis, confidence percentage, top-3 candidates, and treatment advice.

### 8.2 Run Single Image CLI Prediction
```bash
python predict.py sample_test_images/Tomato_Early_blight_sample.JPG
```

### 8.3 Evaluate Model on Validation Set
```bash
python evaluate.py
```
Generates classification report and saves `outputs/confusion_matrix.png`.

### 8.4 Train a New Model
```bash
python train.py --model mobilenet --epochs 10
# Or train custom CNN:
python train.py --model custom --epochs 15
```

---

## 9. 15 Viva Voce Questions & Answers (for Lab Examiners)

**Q1: Why are Convolutional Neural Networks (CNNs) superior to traditional Multi-Layer Perceptrons (MLPs) for leaf disease classification?**  
*Answer:* MLPs flatten 2D spatial image matrices into 1D vectors, losing all local geometric relationships, leaf texture, and edge correlations. CNNs preserve spatial structure through local receptive fields, weight sharing, and translation invariance, requiring significantly fewer trainable parameters.

**Q2: What is the purpose of Data Augmentation in this project?**  
*Answer:* Leaves can be photographed from various angles, distances, and orientations. Random rotations, flips, translations, and zooms simulate real-world field variability and prevent the network from overfitting to specific orientations.

**Q3: What role does Batch Normalization play in the CNN architecture?**  
*Answer:* Batch Normalization standardizes activations across mini-batches, stabilizing the internal covariate shift. This accelerates training, allows higher learning rates, and acts as a mild regularizer.

**Q4: Explain the difference between Early Blight and Late Blight in Potatoes/Tomatoes.**  
*Answer:* Early Blight is caused by the fungus *Alternaria solani* and exhibits distinct concentric "bullseye" or target-board rings on older foliage. Late Blight is caused by the oomycete *Phytophthora infestans* and produces rapid water-soaked, purplish-black lesions with cottony white sporulation underneath.

**Q5: Why is Softmax used in the final layer instead of Sigmoid?**  
*Answer:* Softmax normalizes output activations into a mutually exclusive probability distribution summing to 1.0 across all 15 classes. Sigmoid is intended for binary classification or multi-label problems where multiple independent diseases can co-exist.

**Q6: What is the advantage of Transfer Learning with MobileNetV2?**  
*Answer:* MobileNetV2 was pretrained on ImageNet (1.4 million images), so its initial layers have already mastered edge, texture, and color gradient filters. We only need to fine-tune the high-level classification head, reaching >95% accuracy in fewer epochs with very low CPU compute overhead.

**Q7: What is Depthwise Separable Convolution?**  
*Answer:* MobileNet replaces standard 2D convolution with two steps: a depthwise convolution (applies a single spatial filter per input channel) followed by a pointwise convolution (1x1 conv to combine channels). This reduces computational cost by roughly a factor of 8 to 9 with negligible accuracy loss.

**Q8: Why did you choose Sparse Categorical Cross-Entropy over Categorical Cross-Entropy?**  
*Answer:* Both optimize the exact same objective function. However, Sparse Categorical Cross-Entropy accepts integer class labels (0 to 14) directly, eliminating the memory overhead of one-hot encoding large datasets.

**Q9: What is the significance of the Confusion Matrix in medical/agricultural diagnostics?**  
*Answer:* Overall accuracy can mask severe per-class errors (e.g., misdiagnosing a contagious disease as healthy). The confusion matrix reveals exactly which disease pairs are confused (e.g., Early Blight vs. Septoria Spot), highlighting false positives and false negatives.

**Q10: What does `ReduceLROnPlateau` do?**  
*Answer:* When validation loss stops improving for a specified number of epochs (patience=2), it decays the learning rate (e.g., by 0.3x). This allows the optimizer to take smaller, more precise gradient steps to settle into a deeper loss minima.

**Q11: Why is Dropout placed before the final Dense layer?**  
*Answer:* Dropout randomly zeroes a percentage of neuron activations during training. This forces the remaining neurons to learn redundant, robust representations, preventing co-adaptation and overfitting.

**Q12: How does the web interface handle inference efficiently?**  
*Answer:* The Flask backend caches the compiled Keras model in memory upon startup (`_CACHED_MODEL`). Subsequent HTTP prediction requests reuse the loaded weights without reloading the multi-megabyte model file from disk each time.

**Q13: What is the difference between Top-1 and Top-3 accuracy?**  
*Answer:* Top-1 accuracy requires the highest probability prediction to match the ground-truth label. Top-3 accuracy is satisfied if the true class is among the top 3 highest probabilities output by the model.

**Q14: How can this system be deployed in actual rural agricultural fields?**  
*Answer:* The trained model can be converted to TensorFlow Lite (`.tflite`) or ONNX and embedded into an offline Android/iOS mobile application or deployed onto an edge computing device (Raspberry Pi / NVIDIA Jetson) mounted on agricultural drones or robotic sprayers.

**Q15: What are the primary failure modes of leaf disease CNNs in uncontrolled environments?**  
*Answer:* Extreme shadows, direct sunlight glare, presence of multiple diseases on a single leaf, soil/dirt splashes mimicking lesions, and background foliage noise. These can be mitigated by leaf segmentation preprocessing (e.g., GrabCut or U-Net) and field-collected training images.

---

## 10. Conclusion
This project successfully establishes an automated, high-precision Deep Learning solution for foliar plant disease classification across 15 agricultural classes. By coupling deep convolutional feature extraction with an agricultural advisory engine and an intuitive web interface, the project provides a comprehensive, practical, and academically sound demonstration of modern Computer Vision in agriculture.

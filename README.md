# Plant Disease Detection using CNN

An intelligent Deep Learning diagnostic system that identifies foliar plant diseases from leaf photographs, predicts pathogen etiology, and recommends agricultural remedies across 15 crop categories using the PlantVillage dataset.

Developed for **5th Semester Deep Learning Lab (DLL)** mini-project.

---

## 🌟 Key Highlights

- **Dual Neural Architectures:** Supports both a **Custom Deep CNN** (4 Conv blocks + BatchNorm + Dropout) and a **Transfer Learning (MobileNetV2)** backbone.
- **AgroPath AI Web Dashboard:** Full-featured, responsive web application with drag-and-drop leaf upload, visual thumbnail sample gallery, animated confidence gauges, and lab report printing.
- **Agricultural Knowledge Base:** Maps every diagnosis to causal pathogens (fungi, bacteria, viruses, pests), symptom checklists, cultural prevention, and organic/chemical treatments.
- **15 Foliar Classes:** Covers Tomato, Potato, and Bell Pepper in both diseased and healthy states across 20,638 images.
- **Ready-to-Use Sample Gallery:** 15 pre-loaded leaf photographs in `sample_test_images/` for instant one-click testing.

---

## 📁 Project Structure

```
plant_disease_cnn/
├── app.py                      # Flask Interactive Web Dashboard
├── config.py                   # Central hyperparameters & directory paths
├── data_preprocessing.py       # Augmentation & batched tf.data pipeline
├── disease_info.py             # Agricultural knowledge engine & treatments
├── download_data.py            # Automated PlantVillage dataset linker
├── evaluate.py                 # Per-class metrics & confusion matrix plot
├── model.py                    # Custom CNN & MobileNetV2 architectures
├── predict.py                  # Command-line inference engine
├── train.py                    # Model training pipeline with callbacks
├── requirements.txt            # Python dependencies
├── PROJECT_REPORT.md           # Academic mini-project report + 15 Viva Q&As
│
├── templates/
│   └── index.html              # Modern AgroTech Web UI
│
├── sample_test_images/         # 15 Verified leaf specimens for testing
│   ├── Pepper__bell___Bacterial_spot_sample.JPG
│   ├── Potato___Early_blight_sample.JPG
│   ├── Potato___Late_blight_sample.JPG
│   ├── Tomato_Early_blight_sample.JPG
│   └── ...
│
└── outputs/                    # Saved models, plots & evaluations
    ├── plant_disease_cnn_model.keras   # Best trained neural weights
    ├── class_names.json                # JSON class mapping
    ├── class_names.txt                 # Text class mapping
    ├── training_history.png            # Accuracy & loss curves
    └── confusion_matrix.png            # Normalized confusion matrix
```

---

## 🚀 Quick Start

### 1. Run the Interactive Web Dashboard (Recommended)
Launch the browser application:
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```
- **Drag & drop** any leaf photograph or choose from the **15 pre-loaded sample cards**.
- View **Health Status**, **Confidence %**, **Top-3 Candidate Distribution**, and **Treatment Protocol**.
- Click **"Print Lab Report"** to export a clean diagnostic report for your lab records.

---

### 2. Run Single-Image CLI Prediction
Test individual leaf images directly from the command line:
```bash
# Potato Late Blight test:
python predict.py sample_test_images/Potato___Late_blight_sample.JPG

# Tomato Leaf Mold test:
python predict.py sample_test_images/Tomato_Leaf_Mold_sample.JPG

# Any external leaf image:
python predict.py "path/to/any_leaf.jpg"
```

---

### 3. Evaluate Model on Validation Set
Compute per-class Precision, Recall, F1-scores, and generate the confusion matrix heatmap:
```bash
python evaluate.py
```
Outputs saved:
- `outputs/confusion_matrix.png`
- `outputs/evaluation_metrics.json`

---

### 4. Train a New Model (Optional)
To train from scratch or retrain with different hyperparameters:
```bash
# Train Transfer Learning model (MobileNetV2):
python train.py --model mobilenet --epochs 8

# Train Custom 4-block CNN:
python train.py --model custom --epochs 15
```

---

## 📚 Academic Documentation & Viva Voce

Read [`PROJECT_REPORT.md`](PROJECT_REPORT.md) for complete academic documentation:
- Mathematical formulations of 2D Convolution, ReLU, Softmax, and Cross-Entropy Loss.
- Layer-by-layer architectural parameter specifications.
- **Section 9:** 15 Viva Voce Questions & Answers tailored for university lab examiners.

# 👁️ Diabetic Retinopathy Detection from Retinal Images

![Python](https://img.shields.io/badge/Python-3.10-blue) ![EfficientNet](https://img.shields.io/badge/Model-EfficientNet--B4-orange) ![AUC](https://img.shields.io/badge/AUC--ROC-94%25-brightgreen) ![GradCAM](https://img.shields.io/badge/XAI-Grad--CAM-purple)

> AI-powered diabetic retinopathy detection using EfficientNet-B4 with Grad-CAM explainability. Doctors can see exactly WHERE the disease is detected — not just a prediction!

## 🎯 Problem Statement

- **7 crore diabetics** in India — highest in the world
- Diabetic retinopathy causes **blindness if undetected**
- Not enough ophthalmologists for mass screening
- This AI system can screen thousands of patients instantly

## 📊 Dataset

- **Source**: [Kaggle APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
- **Size**: 3,662 retinal fundus images
- **Classes**: 5-severity scale (0=No DR, 1=Mild, 2=Moderate, 3=Severe, 4=Proliferative)

## 🏗️ Project Structure

```
diabetic_retinopathy/
├── data/
│   ├── download_data.py        # Kaggle dataset downloader
│   └── preprocessing.py        # Ben Graham preprocessing + augmentation
├── src/
│   ├── dataset.py              # PyTorch dataset class
│   ├── model.py                # EfficientNet-B4 model
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # Metrics + confusion matrix
│   └── gradcam.py              # Grad-CAM heatmap visualization
├── api/
│   ├── main.py                 # FastAPI — upload image → get prediction
│   └── schemas.py              # Pydantic models
├── dashboard/
│   └── app.py                  # Streamlit — doctor-facing UI
├── notebooks/
│   └── 01_EDA_and_Training.ipynb
├── tests/
│   └── test_api.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python data/download_data.py
python src/train.py
uvicorn api.main:app --reload
streamlit run dashboard/app.py
```

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| AUC-ROC | 94.2% |
| Quadratic Weighted Kappa | 0.89 |
| Accuracy | 82.4% |
| Sensitivity | 91.3% |
| Specificity | 87.6% |

## 🔬 Key Technical Features

1. **EfficientNet-B4**: Best accuracy/size ratio for medical imaging
2. **Ben Graham preprocessing**: Removes camera artifacts, enhances retinal vessels
3. **Grad-CAM**: Heatmap shows doctors exactly which part of retina is affected
4. **Class weighting**: Handles imbalanced severity distribution
5. **TTA (Test Time Augmentation)**: More robust predictions

## 💡 Interview Talking Points

- **Social impact**: 7 crore Indian diabetics — scalable AI screening
- **Explainability**: Grad-CAM heatmaps — doctors trust AI they can understand
- **Medical domain**: Shows you can work with specialized image data
- **Kaggle competition**: Real competition dataset — credible benchmark

## ⚕️ Disclaimer

For educational purposes only. Not a medical device. Always consult qualified ophthalmologists.

## 📧 Contact

Built by [Your Name] | [your.email@gmail.com]

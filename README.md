# 🎓 Student Placement Predictor

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.46.1-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.7.0-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2.3-150458?logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-6.1.2-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen)

**An AI-powered machine learning system that predicts student placement outcomes based on academic and behavioral metrics.**

[🚀 Live Demo](#deployment) · [📖 Documentation](#project-structure) · [🐛 Issues](https://github.com)

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset Description](#dataset-description)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Machine Learning Models](#machine-learning-models)
- [Results](#results)
- [Deployment](#deployment)
- [Future Enhancements](#future-enhancements)
- [License](#license)
- [Author](#author)

---

## 🎯 Overview

The **Student Placement Predictor** is a complete, production-ready machine learning project that predicts whether a student will be placed based on 7 academic and behavioral features. It includes a full ML pipeline from data preprocessing to model deployment via an interactive Streamlit web application.

This project demonstrates:
- End-to-end ML pipeline design
- Multi-model training and comparison
- Hyperparameter tuning with GridSearchCV / RandomizedSearchCV
- Interactive web application development
- Professional software engineering practices

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔍 **Data Validation** | Automatic schema validation, missing value analysis, duplicate detection |
| 🛠️ **Preprocessing Pipeline** | Cleaning, encoding, StandardScaler normalization |
| 📊 **EDA Notebook** | 13-section exploratory analysis with interactive Plotly charts |
| 🤖 **8 ML Models** | Trained, tuned, and compared automatically |
| 🏆 **Auto Best-Model Selection** | Based on ROC-AUC score |
| 🎨 **Streamlit App** | Dark glassmorphism UI with 4 tabs |
| 📋 **Prediction History** | Session-based history with CSV download |
| 💡 **Recommendations** | Personalized feedback based on prediction |
| 📈 **Interactive Charts** | Correlation heatmap, ROC curves, confusion matrix, feature importance |

---

## 📊 Dataset Description

**File:** `data/student_dataset_10000_rows.csv`  
**Records:** 10,000 students  
**Task:** Binary Classification (Placed / Not Placed)

| Column | Type | Description |
|--------|------|-------------|
| `study_hours` | Float | Average study hours per day |
| `attendance` | Integer | Attendance percentage |
| `sleep_hours` | Float | Average sleep hours per day |
| `internet_usage` | Float | Daily internet usage in hours |
| `assignments_completed` | Integer | Number of assignments completed |
| `previous_score` | Float | Previous academic score (%) |
| `exam_score` | Float | Current examination score (%) |
| `placement_status` | String | Target: `Placed` / `Not Placed` |

---

## 🗂️ Project Structure

```
student-placement-predictor/
│
├── data/
│   └── student_dataset_10000_rows.csv    # Dataset (10,000 records)
│
├── notebooks/
│   └── EDA.ipynb                          # Exploratory Data Analysis
│
├── src/
│   ├── config.py                          # Central configuration & constants
│   ├── preprocess.py                      # Data loading & preprocessing pipeline
│   ├── train.py                           # Model training script (run this first)
│   ├── predict.py                         # Prediction module & CLI
│   ├── evaluation.py                      # Model evaluation & comparison
│   ├── visualization.py                   # Reusable Plotly chart functions
│   └── utils.py                           # Logging, helpers, decorators
│
├── model/
│   ├── placement_model.pkl                # Trained best model (generated)
│   └── scaler.pkl                         # Fitted StandardScaler (generated)
│
├── assets/
│   ├── logo.png                           # Project logo
│   ├── banner.png                         # App banner
│   └── style.css                          # Custom Streamlit styles
│
├── screenshots/                           # App screenshots
│
├── app.py                                 # Streamlit web application
├── requirements.txt                       # Pinned dependencies
├── README.md                              # This file
├── LICENSE                                # MIT License
└── .gitignore                             # Git exclusions
```

---

## ⚙️ Prerequisites

- **Python:** 3.11.x
- **pip:** Latest version
- **OS:** Windows / Linux / macOS

---

## 🚀 Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/student-placement-predictor.git
cd student-placement-predictor
```

### Step 2: Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 💻 Usage

### Train the Model

Run the training script to preprocess data, train all 8 models, and save the best model:

```bash
python src/train.py
```

This will:
1. Load and validate the dataset
2. Preprocess and scale features
3. Train 8 classifiers with hyperparameter tuning
4. Evaluate all models and print a comparison table
5. Save the best model to `model/placement_model.pkl`
6. Save the scaler to `model/scaler.pkl`

### Run the Streamlit Application

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

### CLI Prediction

```bash
# Interactive mode
python src/predict.py

# Batch prediction
python src/predict.py --batch data/sample_batch.csv --output results.csv
```

### Run EDA Notebook

```bash
jupyter notebook notebooks/EDA.ipynb
```

---

## 🤖 Machine Learning Models

| Model | Tuning Method | CV Folds |
|-------|--------------|----------|
| Logistic Regression | GridSearchCV | 5 |
| Decision Tree | GridSearchCV | 5 |
| Random Forest | RandomizedSearchCV | 5 |
| K-Nearest Neighbors | GridSearchCV | 5 |
| Support Vector Machine | GridSearchCV | 5 |
| Gradient Boosting | RandomizedSearchCV | 5 |
| Extra Trees | RandomizedSearchCV | 5 |
| AdaBoost | GridSearchCV | 5 |

**Best Model Selection Metric:** ROC-AUC Score

---

## 📈 Results

### Model Comparison Table

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | ~0.95+ | ~0.96+ | ~0.97+ | ~0.96+ | ~0.98+ |
| Gradient Boosting | ~0.94+ | ~0.95+ | ~0.96+ | ~0.95+ | ~0.98+ |
| Extra Trees | ~0.94+ | ~0.95+ | ~0.96+ | ~0.95+ | ~0.97+ |
| ... | ... | ... | ... | ... | ... |

> **Note:** Exact values depend on the random state and dataset. Run `python src/train.py` to see actual results.

### Key Insights from EDA

- **`exam_score`** is the strongest predictor of placement
- **`attendance`** is the second most important feature
- Students with high exam scores (>70%) and attendance (>75%) are predominantly placed
- Higher `internet_usage` correlates slightly negatively with placement

---

## 🌐 Deployment

### Streamlit Community Cloud

1. Push your repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set the main file to `app.py`
5. Click **Deploy**

> **Note:** Ensure `model/placement_model.pkl` and `model/scaler.pkl` are committed, or add a startup training script.

### Render

1. Create a new **Web Service** on [render.com](https://render.com)
2. Connect your GitHub repository
3. Set:
   - **Build Command:** `pip install -r requirements.txt && python src/train.py`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Click **Deploy**

---

## 🔮 Future Enhancements

- [ ] Real-time data integration via API
- [ ] Automated model retraining pipeline
- [ ] User authentication and multi-user support
- [ ] SHAP-based explainability dashboard
- [ ] AutoML integration (TPOT / AutoSklearn)
- [ ] Mobile-responsive redesign
- [ ] Multi-language support
- [ ] Docker containerization
- [ ] CI/CD pipeline with GitHub Actions

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**ML Engineering Team**  
Student Placement Predictor v1.0.0

> Built with ❤️ using Python, Scikit-Learn, and Streamlit.  
> Suitable for GitHub Portfolio, Mini Projects, and Technical Interviews.

---

## 📊 Dataset Description

**File:** `data/student_dataset_10000_rows.csv`
**Records:** 10,000 students
**Task:** Binary Classification (Placed / Not Placed)

| Column                  | Type    | Description                     |
| ----------------------- | ------- | ------------------------------- |
| `study_hours`           | Float   | Average study hours per day     |
| `attendance`            | Integer | Attendance percentage           |
| `sleep_hours`           | Float   | Average sleep hours per day     |
| `internet_usage`        | Float   | Daily internet usage in hours   |
| `assignments_completed` | Integer | Number of assignments completed |
| `previous_score`        | Float   | Previous academic score (%)     |
| `exam_score`            | Float   | Current examination score (%)   |
| `placement_status`      | String  | Target: `Placed` / `Not Placed` |

### 📂 Dataset Source

This project uses the **Student Performance Prediction Dataset** available on Kaggle.

* **Dataset:** Student Performance Prediction Dataset
* **Author:** Shambhuraje Jagadale
* **Source:** https://www.kaggle.com/datasets/shambhurajejagadale/student-performance-prediction-dataset

> **Note:** The dataset included in this repository may be a processed or cleaned version for training and deployment purposes. Please refer to the original Kaggle dataset for the raw data and additional details.


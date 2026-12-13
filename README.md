# 🚀 SupplySense AI
### Predictive Supply Chain Intelligence and Demand Optimization using MLOps

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?logo=streamlit)](https://supplysense-ai-mevjvujx4zxorsqqhurwtm.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED?logo=docker)](https://www.docker.com/)

**🌐 Live Dashboard:** https://supplysense-ai-mevjvujx4zxorsqqhurwtm.streamlit.app/

## 📌 Project Overview

SupplySense AI is a machine-learning project designed to analyze historical retail sales, forecast future demand, evaluate model performance, and demonstrate an end-to-end MLOps workflow.

The project uses historical store-item sales data to identify demand patterns and generate sales forecasts. It combines machine learning, data analytics, model monitoring, Docker, CI/CD, and cloud deployment in an interactive dashboard.

## ✨ Key Features

- Data preprocessing and feature engineering.
- Exploratory Data Analysis (EDA).
- Store-wise and product-wise sales analysis.
- Demand forecasting using Random Forest.
- Advanced forecasting using lag and rolling-average features.
- Model evaluation using MAE, RMSE, and R².
- MLflow experiment tracking.
- Data drift reporting using Evidently.
- Data validation using Pandera.
- Automated testing using pytest.
- Docker containerization.
- GitHub Actions CI/CD.
- Docker image publishing to GitHub Container Registry.
- Interactive Streamlit dashboard.
- Cloud deployment using Streamlit Community Cloud.

## 📊 Dataset

This project uses the **Store Item Demand Forecasting Challenge** dataset from Kaggle.

Dataset source:  
https://www.kaggle.com/competitions/demand-forecasting-kernels-only

### Dataset Details

- Total records: 913,000
- Number of stores: 10
- Number of products: 50
- Missing values: None in the original dataset.

### Dataset Columns

| Column | Description |
|---|---|
| date | Date of the sales record |
| store | Store identifier |
| item | Product identifier |
| sales | Number of units sold |

Store and product values are numerical IDs from the original dataset, not descriptive names.

## 🤖 Machine Learning Approach

### Data Preprocessing

The preprocessing pipeline includes:

- Date conversion.
- Year extraction.
- Month extraction.
- Day extraction.
- Day-of-week extraction.
- Week-of-year extraction.
- Quarter extraction.
- Weekend identification.

### Advanced Feature Engineering

The advanced forecasting model uses:

- Lag 1.
- Lag 7.
- Lag 28.
- 7-day rolling mean.
- 28-day rolling mean.

### Model Training

Random Forest Regression is used for demand prediction.

The dataset is split chronologically to preserve the time-series order.

Split date: **2016-12-31**

## 📈 Model Performance

Recorded evaluation results for the advanced Random Forest model:

| Metric | Result |
|---|---:|
| MAE | 6.3059 |
| RMSE | 8.2232 |
| R² Score | 0.9321 |
| Training Records | 716,500 |
| Testing Records | 182,500 |

**Note:** These advanced-model test metrics are one-step-ahead results using actual historical sales to construct test-period lag features. They should not be interpreted as recursive multi-day forecasting accuracy.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Experiment Tracking | MLflow |
| Data Drift | Evidently |
| Data Validation | Pandera |
| Testing | pytest |
| Model Persistence | Joblib |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Container Registry | GitHub Container Registry |
| Cloud Deployment | Streamlit Community Cloud |

## 📂 Project Structure

```text
SupplySense-AI/
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── data_preprocessing.py
│   ├── data_validation.py
│   ├── eda.py
│   ├── advanced_forecasting.py
│   └── model_monitoring.py
│
├── models/
│
├── reports/
│   └── figures/
│
├── monitoring/
│
├── tests/
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── docker-ci.yml
│
├── Dockerfile
├── .dockerignore
├── .gitignore
└── requirements.txt
```

Some generated datasets and large model files may be excluded from GitHub. Run the relevant preprocessing and training scripts to regenerate local artifacts.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/bhavanamallemputi-jpg/SupplySense-AI.git
```

```bash
cd SupplySense-AI
```

### 2. Create a Virtual Environment

```powershell
python -m venv venv
```

### 3. Activate the Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Add the Dataset

Download the Kaggle dataset and place `train.csv` inside:

```text
data/raw/train.csv
```

### 6. Run Data Preprocessing

```powershell
python src/data_preprocessing.py
```

### 7. Run Exploratory Data Analysis

```powershell
python src/eda.py
```

### 8. Launch the Streamlit Dashboard

```powershell
streamlit run app/app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 🐳 Docker Deployment

### Build Docker Image

```powershell
docker build -t supplysense-ai .
```

### Run Docker Container

```powershell
docker run -d -p 8501:8501 --name supplysense-container supplysense-ai
```

Open:

```text
http://localhost:8501
```

### Stop the Container

```powershell
docker stop supplysense-container
```

### Remove the Container

```powershell
docker rm supplysense-container
```

## 🔄 MLOps and CI/CD Workflow

The project demonstrates the following workflow:

1. Data collection and validation.
2. Data preprocessing and feature engineering.
3. Exploratory data analysis.
4. Machine-learning model training.
5. Model evaluation.
6. Experiment tracking using MLflow.
7. Historical data drift analysis using Evidently.
8. Automated testing using pytest.
9. Docker image creation.
10. GitHub Actions CI/CD execution.
11. Docker image publishing to GitHub Container Registry.
12. Streamlit Community Cloud deployment.

### CI/CD

GitHub Actions automates testing and Docker image building.

When code is pushed to the main branch, the workflow runs the configured checks and builds and publishes the Docker image to GitHub Container Registry.

### Model Monitoring

Evidently is used to generate a data drift report comparing historical reference data with a later period.

The current report is an offline historical comparison, not continuous live production monitoring.

## 📊 Streamlit Dashboard

The interactive dashboard includes:

1. Executive Overview
2. Demand Forecasting
3. Store & Product Analytics
4. Data Explorer
5. Model Performance
6. Advanced Forecasting

Users can explore historical sales, filter by store and product IDs, examine model performance, and generate demand forecasts.

### 🌐 Live Application

**[Click here to open SupplySense AI](https://supplysense-ai-mevjvujx4zxorsqqhurwtm.streamlit.app/)**

## 🚀 Future Improvements

- Recursive multi-step forecasting evaluation.
- Prediction intervals and uncertainty estimation.
- Inventory optimization.
- Safety stock calculation.
- Reorder point prediction.
- Supplier lead-time integration.
- Real-time demand monitoring.
- Automated model retraining.
- Descriptive store and product metadata.

**Current scope:** The dataset does not include inventory levels, supplier lead times, or replenishment costs. Therefore, the application currently forecasts demand rather than calculating optimized inventory or reorder quantities.

## 👩‍💻 Author

**Bhavana Mallemputi**

GitHub:  
https://github.com/bhavanamallemputi-jpg

Live Project:  
https://supplysense-ai-mevjvujx4zxorsqqhurwtm.streamlit.app/

---

⭐ If you find this project interesting, please explore the repository and the live dashboard!
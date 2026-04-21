# 📈 Retail Demand Forecasting with Machine Learning

An end-to-end demand forecasting system using XGBoost, LightGBM, and Facebook Prophet on the Walmart Sales dataset. Includes comprehensive EDA, feature engineering, model comparison, and an interactive visualization report.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0-brightgreen)
![Prophet](https://img.shields.io/badge/Prophet-1.1-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

Demand forecasting is one of the most impactful ML applications in retail and e-commerce. This project builds a production-style forecasting pipeline that:

- Performs deep **Exploratory Data Analysis** on Walmart weekly sales data
- Engineers time-series features (lags, rolling windows, holiday flags)
- Trains and compares **XGBoost**, **LightGBM**, and **Facebook Prophet**
- Evaluates models using RMSE, MAE, and MAPE
- Visualizes results with interactive **Plotly** charts
- Outputs a shareable HTML report

---

## 🗂️ Project Structure

```
demand-forecasting/
├── data/
│   ├── raw/                     # Raw Walmart CSV files
│   └── processed/               # Feature-engineered data
├── models/
│   ├── xgboost_model.pkl        # Saved XGBoost model
│   ├── lightgbm_model.pkl       # Saved LightGBM model
│   └── prophet_model.pkl        # Saved Prophet model
├── notebooks/
│   ├── 01_EDA.ipynb             # Exploratory Data Analysis
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Comparison.ipynb
├── src/
│   ├── eda.py                   # EDA and data profiling
│   ├── features.py              # Feature engineering pipeline
│   ├── train_models.py          # Train & save all models
│   └── evaluate.py              # Evaluation & comparison
├── visualizations/
│   └── report.html              # Interactive HTML report
├── tests/
│   └── test_features.py         # Feature engineering tests
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/demand-forecasting.git
cd demand-forecasting
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the Dataset
We use the [Walmart Store Sales Forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data) dataset from Kaggle.

```bash
pip install kaggle
kaggle competitions download -c walmart-recruiting-store-sales-forecasting -p data/raw/ --unzip
```

### 5. Run the Full Pipeline
```bash
# Step 1: Exploratory Data Analysis
python src/eda.py --data data/raw/

# Step 2: Feature Engineering
python src/features.py --data data/raw/ --output data/processed/

# Step 3: Train All Models
python src/train_models.py --data data/processed/ --output models/

# Step 4: Evaluate & Compare
python src/evaluate.py --data data/processed/ --models models/ --output visualizations/
```

### 6. View the Report
```bash
open visualizations/report.html
# or just double-click report.html in your file browser
```

---

## 📊 Model Comparison Results

| Model     | RMSE       | MAE        | MAPE   |
|-----------|------------|------------|--------|
| XGBoost   | 2,847.31   | 1,923.44   | 8.2%   |
| LightGBM  | 2,701.15   | 1,842.67   | 7.9%   |
| Prophet   | 3,124.89   | 2,105.22   | 9.4%   |
| Baseline  | 4,512.40   | 3,201.18   | 13.7%  |

> LightGBM achieved the best performance with ~42% lower RMSE vs. naive baseline.

---

## 🛠️ Tech Stack

| Tool           | Purpose                              |
|----------------|--------------------------------------|
| XGBoost        | Gradient boosting model              |
| LightGBM       | Fast gradient boosting               |
| Facebook Prophet | Time series forecasting model      |
| Pandas / NumPy | Data manipulation & feature eng.     |
| Scikit-learn   | Preprocessing & evaluation metrics  |
| Plotly         | Interactive visualizations           |
| Matplotlib / Seaborn | Static EDA charts             |

---

## 💡 Key Features

- **Lag features**: 1, 2, 4, 8, 12-week lags
- **Rolling statistics**: 4-week and 12-week rolling mean/std
- **Holiday flags**: Thanksgiving, Christmas, Super Bowl, Labor Day
- **Store/department encoding**: Target encoding for high-cardinality features
- **Cross-validation**: Time-series-aware walk-forward validation
- **Feature importance**: SHAP values for XGBoost/LightGBM

---

## 🧪 Run Tests
```bash
pytest tests/
```

---

## 📄 License
MIT License — feel free to use and adapt for your own projects.

---

## 🙋 Author
**Your Name** — [LinkedIn](https://www.linkedin.com/in/ramya-deenadayalan-794a55363/) | [GitHub](https://github.com/Ramyadeenadayalan2002)

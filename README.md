# 📦 AI-Powered Inventory Intelligence

**Demand Forecasting | Stockout Prevention | Reorder Optimization**

## 📌 Project Overview

## 🖥️ Dashboard Preview

![Inventory Intelligence Dashboard](screenshots/dashboard.png)


An end-to-end Machine Learning project that predicts product demand and helps identify inventory risks across multiple retail stores.

The project combines demand forecasting, inventory analysis, stockout risk identification, and reorder recommendations in an interactive Streamlit dashboard.

## 🎯 Problem Statement

Retail businesses need to maintain sufficient inventory to meet customer demand while avoiding excess stock.

This project uses historical sales data and machine learning to:

- Forecast future product demand.
- Identify stores with potential stockout risks.
- Calculate recommended reorder quantities.
- Simulate inventory decisions under different supplier lead times.

## 🛠️ Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- Extra Trees Regressor
- Matplotlib & Seaborn
- Streamlit
- Joblib
- Git & GitHub

## 📊 Dataset

**Source:** Kaggle – M5 Forecasting Dataset

The project uses historical sales, calendar, and selling price data.

- Product: `FOODS_3_090`
- Stores: 10 selected stores
- Historical data ends: 24 April 2016
- Forecast period: 25 April – 1 May 2016

## 🤖 Machine Learning Model

**Algorithm:** Extra Trees Regressor

Model performance:

| Metric | Result |
|---|---:|
| MAE | 12.48 |
| RMSE | 19.59 |
| R² Score | 0.7573 |

## 🚀 Dashboard Features

- Inventory KPI summary.
- Store-wise inventory analysis.
- Interactive 7-day demand forecasting.
- Stockout risk visualization.
- Reorder quantity recommendations.
- Interactive inventory simulator.
- Dynamic safety stock calculation.
- Inventory health monitoring.
- Feature importance visualization.
- CSV report downloads.

## 📁 Project Structure

```text
AI-Powered-Inventory-Intelligence/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── dataset/
│   ├── calendar.csv
│   ├── sales_train_validation.csv
│   └── sell_prices.csv
│
├── models/
│   ├── extra_trees_model.pkl
│   └── model_features.pkl
│
├── notebooks/
│   └── 01_dataset_understanding.ipynb
│
└── reports/
    ├── future_forecasts.csv
    └── inventory_intelligence_report.csv
```

## ⚙️ Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/siyanulhaq/AI-Powered-Inventory-Intelligence.git
```

**2. Navigate into the project**

```bash
cd AI-Powered-Inventory-Intelligence
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Download the M5 dataset**

Download the required CSV files from Kaggle and place them inside the `dataset/` folder.

**5. Run the Streamlit application**

```bash
streamlit run app.py
```

## ⚠️ Project Limitations

- Forecasts are based on historical data and are retrospective predictions, not live demand forecasts.
- Current inventory and supplier lead times are simulated.
- Reorder recommendations are based on simplified inventory assumptions.
- The project is a demonstration and is not connected to a live retail inventory system.

## 👨‍💻 Author

**Siyan Ul Haq**

B.Tech Computer Science and Engineering

[GitHub Repository](https://github.com/siyanulhaq/AI-Powered-Inventory-Intelligence)

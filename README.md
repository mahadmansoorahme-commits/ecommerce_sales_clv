# Customer Churn Prediction + CLV Segmentation

A full end-to-end data science project on real e-commerce transaction data. The system predicts which customers are likely to churn, estimates their lifetime value, and segments them into actionable business groups.

---

## Business Problem

Every e-commerce company loses customers silently. Without a system to identify at-risk customers early, businesses waste retention budgets on the wrong people and lose their most valuable ones without warning.

This project answers three questions:
1. Which customers are about to leave?
2. How much is each customer worth?
3. Which customer group should we prioritize?

---

## Dataset

**Online Retail II** — UCI Machine Learning Repository  
UK-based online retailer | 1M+ transactions | 2009 to 2011  
Link: https://archive.ics.uci.edu/dataset/502/online+retail+ii

---

## Project Structure

ecommerce-churn-clv/
├── data/
│   ├── raw/                        # Original dataset
│   └── processed/                  # Cleaned and feature engineered notebooks/
│   ├── 01_data_cleaning.ipynb      # Data cleaning pipeline
│   ├── 02_eda.ipynb                # Exploratory data analysis
│   ├── 03_feature_engineering.ipynb # RFM + behavioral + advanced 
models/
├── churn_model.pkl
├── churn_scaler.pkl
├── clv_model.pkl
├── segmentation_model.pkl
├── segmentation_scaler.pkl
│
features
│   ├── 04_churn_model.ipynb        # Churn prediction with XGBoost
│   ├── 05_clv.ipynb                # CLV estimation with Gradient Boosting
│   └── 06_segmentation.ipynb       # KMeans customer segmentation
├── outputs/
│   └── figures/                    # All generated charts
├── requirements.txt
└── README.md

---

## Pipeline Overview

### Phase 1: Data Cleaning
- Removed cancelled orders, missing customer IDs, and zero value transactions
- Removed internal test entries
- Engineered revenue column
- Final clean dataset: 700k+ rows

### Phase 2: Exploratory Data Analysis
- Monthly revenue and order trends
- Top countries and products by revenue
- Customer purchase frequency distribution
- Order activity heatmap by day and hour

### Phase 3: Feature Engineering
Built 17 features per customer:

| Feature | Description |
|---|---|
| Frequency | Number of unique orders |
| Monetary | Total revenue generated |
| AvgOrderValue | Average spend per order |
| UniqueProducts | Number of distinct products bought |
| TotalQuantity | Total items purchased |
| CustomerLifespan | Days between first and last purchase |
| AvgDaysBetweenOrders | Average gap between orders |
| CancelledOrders | Number of cancellations |
| RevMomentum | Revenue trend last 3M vs previous 3M |
| OrderMomentum | Order trend last 3M vs previous 3M |

### Phase 4: Churn Prediction
- Churn defined as no purchase in last 90 days
- Baseline: Logistic Regression
- Final model: XGBoost with class imbalance handling

| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.8073 |
| XGBoost | 0.8226 |
| XGBoost CV Mean | 0.7858 |

### Phase 5: CLV Estimation
- Observation window: first 6 months of customer history
- Target: revenue in next 6 months
- Model: Gradient Boosting Regressor on log transformed CLV

| Metric | Value |
|---|---|
| MAE | £791.63 |
| RMSE | £2144.72 |
| R2 | 0.27 |

Note: R2 is intentionally low due to high value outliers in real retail data. The model performs well on the majority of customers but underestimates extreme spenders, a known limitation of tree based regressors on skewed targets.

### Phase 6: Customer Segmentation
KMeans clustering on behavioral and CLV features, visualized with PCA.

| Segment | Customers | Avg CLV | Avg Churn Prob | Avg Orders |
|---|---|---|---|---|
| Champions | 17 | £33,775 | 0.19 | 69.9 |
| Loyal Customers | 1499 | £960 | 0.21 | 7.9 |
| At Risk | 1313 | £86 | 0.60 | 2.0 |

---

## Key Insights

- 17 Champions generate disproportionate revenue, classic 80/20 rule in action
- 1313 At Risk customers have 60% churn probability and need immediate retention campaigns
- Monetary value and order frequency are the strongest predictors of both churn and CLV

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas | Data manipulation |
| Scikit-learn | Modeling and clustering |
| XGBoost | Churn prediction |
| Matplotlib / Seaborn | Visualization |
| Jupyter Notebook | Development environment |

---

## Setup

```bash
git clone https://github.com/yourusername/ecommerce-churn-clv.git
cd ecommerce-churn-clv
pip install -r requirements.txt
```

Download the dataset from the UCI link above and place it in `data/raw/`.

Run notebooks in order from 01 to 06.

---

## Author

**Mahad**  
Data Scientist | Python | Machine Learning  
[LinkedIn](https://www.linkedin.com/in/muhammad-mahad-772a182a6/) 
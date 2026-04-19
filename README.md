# 🏚️ Bankruptcy Prediction — Altman Z-Score + Machine Learning

## 📌 Description
Predictive model to identify companies at risk of bankruptcy using classical
financial theory (Altman Z-Score) combined with modern Machine Learning.
Compares Logistic Regression, Random Forest, and XGBoost on real financial
ratios from 6,819 companies.

## 🎯 Objectives
- Apply the Altman Z-Score model (1968) as a financial baseline
- Build ML models using 95 financial ratios as features
- Handle severe class imbalance with SMOTE
- Interpret predictions with SHAP feature importance
- Identify key financial indicators of bankruptcy risk

## 🛠️ Tech Stack
- Python 3.11
- Scikit-learn — Logistic Regression, Random Forest
- XGBoost — gradient boosting
- imbalanced-learn — SMOTE oversampling
- SHAP — model explainability
- Matplotlib, Seaborn — visualizations

## 📊 Dataset
[Company Bankruptcy Prediction — Kaggle](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction)
- 6,819 companies | 95 financial ratio features
- Target: Bankrupt (1) vs Non-bankrupt (0)
- Severely imbalanced — requires SMOTE
- ✅ Dataset included in repo (~1MB)

## 📈 Results

| Model | AUC-ROC | Avg Precision |
|-------|---------|---------------|
| 🏆 Random Forest | **0.9429** | **0.4925** |
| XGBoost | 0.9427 | 0.4236 |
| Logistic Regression | 0.9053 | 0.2953 |

**Key findings:**
- 🏆 **Random Forest** achieves the best AUC-ROC (0.9429) and Avg Precision
- 📊 Both tree-based models significantly outperform Logistic Regression
- ⚠️ Low Avg Precision across all models reflects extreme class imbalance
  (~3% bankruptcy rate) — a common challenge in real-world financial datasets
- 🔍 **SHAP analysis** reveals the most predictive features are liquidity
  ratios, profitability indicators, and debt coverage metrics

## 💡 Altman Z-Score Reference
The classical Altman Z-Score (1968) formula:

**Z = 1.2·X1 + 1.4·X2 + 3.3·X3 + 0.6·X4 + 1.0·X5**

| Component | Ratio | Zone |
|-----------|-------|------|
| X1 | Working Capital / Total Assets | |
| X2 | Retained Earnings / Total Assets | |
| X3 | EBIT / Total Assets | |
| X4 | Market Value Equity / Total Liabilities | |
| X5 | Revenue / Total Assets | |
| **Z > 2.99** | | ✅ Safe |
| **1.81 < Z < 2.99** | | ⚠️ Grey Zone |
| **Z < 1.81** | | 🚨 Distress |

## 📁 Repository Structure
bankruptcy-prediction-altman/
├── data/
│   └── raw/                  # bankruptcy_data.csv (~1MB, included)
├── notebooks/
│   └── 01_Bankruptcy_Prediction.ipynb
├── reports/
│   └── figures/              # roc_bankruptcy.png, shap_importance.png
├── src/
│   ├── data_loader.py
│   ├── altman.py
│   ├── models.py
│   └── evaluate.py
├── requirements.txt
├── .gitignore
└── main.py


## 🚀 How to Run
git clone https://github.com/gmespinozar15/bankruptcy-prediction-altman
cd bankruptcy-prediction-altman
pip install -r requirements.txt
jupyter lab


## 📚 References
- Altman, E. I. (1968). *Financial Ratios, Discriminant Analysis and the
  Prediction of Corporate Bankruptcy*. Journal of Finance.

## 👩‍💻 Author
Gabriela Espinoza — [LinkedIn](www.linkedin.com/in/gabriela-espinoza-a75447388) · [GitHub](https://github.com/gmespinozar15)
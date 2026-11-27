# Customer Churn Prediction | XGBoost

A binary classification model that predicts whether a subscription customer will churn, using tenure, support activity, payment behavior, satisfaction, and contract type.

## Key Results

On a held-out test set (stratified 70/30 split, `random_state=42`), the final 6-feature XGBoost model achieved:

| Metric | Score |
|---|---:|
| Accuracy | 88.65% |
| Precision (churn class) | 77.65% |
| Recall (churn class) | 88.32% |
| F1-score (churn class) | 82.64% |
| ROC-AUC | 0.9457 |

Recursive feature elimination reduced the input from 24 features to 6 with almost no loss in performance (ROC-AUC 0.9460 to 0.9457).

## Problem Statement

Customer churn is a significant challenge for subscription-based businesses. Identifying customers at risk of leaving helps organizations improve retention strategies, optimize customer experience, and reduce revenue loss. This project addresses the problem with supervised machine learning.

## Dataset

- **Target:** `1` = churned customer, `0` = customer who stayed.
- **Features:** 24 features after encoding, reduced to 6 by feature selection.
- **Class balance:** roughly 31% churn. A majority-class baseline reaches 69.41% accuracy, which is why accuracy alone is not a sufficient metric here.
- **Source:** [DATASET SOURCE AND LINK, and whether it is real or synthetic]
- **Rows:** [NUMBER OF ROWS]

## Model Overview

| Component | Implementation |
|---|---|
| Algorithm | XGBoost Classifier |
| Problem type | Binary classification |
| Feature scaling | `StandardScaler` (applied to the numeric columns in `num_cols`) |
| Feature selection | RFECV, 6 features retained |
| Decision threshold | Default 0.5 |
| Model format | Joblib |

### Hyperparameters

`n_estimators=300`, `max_depth=5`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`, `eval_metric="logloss"`, `objective="binary:logistic"`

### Why XGBoost?

A Decision Tree trained on the same six features performs very similarly (see below). XGBoost has slightly higher precision and ROC-AUC, while the Decision Tree has higher recall. The differences are small, so a simple tree is also a reasonable choice if interpretability matters more than the last bit of precision.

## Selected Features

| Feature | Description |
|---|---|
| `tenure_months` | How long the customer has been subscribed |
| `support_calls` | Number of customer support calls |
| `late_payments` | Number of late payments |
| `satisfaction_score` | Customer satisfaction score |
| `contract_type_1` | One-hot indicator for a contract category (the omitted category is the reference) |
| `contract_type_2` | One-hot indicator for a second contract category |

### Feature Importance

Importance scores come from the trained model's `feature_importances_`, which is based on gain for XGBoost's scikit-learn interface. They show how much the model relies on each feature, not causal effects.

| Feature | Importance |
|---|---:|
| `contract_type_1` | 46.92% |
| `contract_type_2` | 30.75% |
| `satisfaction_score` | 9.31% |
| `support_calls` | 7.95% |
| `late_payments` | 3.09% |
| `tenure_months` | 1.98% |

The two contract indicators together account for about 77% of the importance, so the model depends mostly on contract type. Tenure is likely correlated with contract type, which may explain its low score.

## Evaluation

Training used a stratified 70/30 split. RFECV and the scaler were fit on the training data only, and all reported metrics are from the held-out test set.

### Test set performance (selected features)

| Model | Features | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 6 | 0.8865 | 0.7624 | 0.9139 | 0.8313 | 0.9456 |
| **XGBoost** | **6** | **0.8865** | **0.7765** | **0.8832** | **0.8264** | **0.9457** |

### 5-fold stratified cross-validation (training data)

| Model | Mean ROC-AUC |
|---|---:|
| Decision Tree | 0.9465 |
| **XGBoost** | **0.9463** |

### XGBoost: all features vs. selected features

| Feature set | Features | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| All features | 24 | 0.8872 | 0.7785 | 0.8822 | 0.8271 | 0.9460 |
| **Selected features** | **6** | **0.8865** | **0.7765** | **0.8832** | **0.8264** | **0.9457** |

The 6-feature model is far more compact with nearly identical performance.

### Baseline

A majority-class baseline achieves 69.41% accuracy and 0.5000 ROC-AUC, with zero precision and recall for the churn class.

### Limitations

- The default 0.5 threshold balances precision and recall. For a retention campaign you may want to lower it to catch more churners at the cost of more false alarms.
- The model relies heavily on contract type and has not been checked for fairness across customer groups.
- Results come from a single dataset and have not been validated on new data.

## Getting Started

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook notebooks/churn_prediction.ipynb
```

Python 3.10 or 3.11 is recommended. The pinned `scikit-learn==1.3.0` matches the scaler stored in the model artifact, so keep the versions in `requirements.txt` when loading it.

## Making Predictions

> **Security note:** `joblib.load` can execute arbitrary code. Only load model files from sources you trust.

```python
import joblib
import pandas as pd

artifacts = joblib.load("models/churn_model.joblib")

model = artifacts["model"]
scaler = artifacts["scaler"]
num_cols = artifacts["num_cols"]
selected_features = artifacts["selected_features"]
all_columns = artifacts["all_columns"]

# 1. Build a row with every column the pipeline was trained on.
#    Columns not set below default to 0, so replace them with real values.
sample = pd.DataFrame(0.0, index=[0], columns=all_columns)
sample.loc[0, "tenure_months"] = 12
sample.loc[0, "support_calls"] = 4
sample.loc[0, "late_payments"] = 2
sample.loc[0, "satisfaction_score"] = 3
sample.loc[0, "contract_type_1"] = 1   # one-hot contract encoding

# 2. Scale the numeric columns with the fitted scaler.
sample[num_cols] = scaler.transform(sample[num_cols])

# 3. Keep only the six selected features, in the trained order.
X_selected = sample[selected_features]

# 4. Predict (1 = churn, 0 = stayed).
prediction = model.predict(X_selected)[0]
churn_probability = model.predict_proba(X_selected)[0, 1]

print(f"Predicted class: {prediction}, churn probability: {churn_probability:.2%}")
```

Raw customer data must go through the same encoding and feature engineering used in the notebook before step 1.

## Project Structure

```text
customer-churn-prediction/
├── notebooks/
│   └── churn_prediction.ipynb
├── models/
│   └── churn_model.joblib
├── images/
│   └── visualizations/
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Matplotlib, Seaborn, Jupyter Notebook

## Future Improvements

- Deploy the model with Flask or FastAPI.
- Build an interactive interface with Streamlit.
- Tune hyperparameters.
- Explain predictions with SHAP.
- Monitor performance and data drift.
- Evaluate fairness across customer groups.

## License

Released under the [MIT License](LICENSE).

## Author

**Youssef Mohey**, Machine Learning & Data Science
GitHub: [your-username](https://github.com/your-username) · LinkedIn: [your-profile](https://www.linkedin.com/in/your-profile)

If you find this project useful, feel free to ⭐ star the repository!

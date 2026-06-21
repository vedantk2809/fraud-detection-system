# Fraud Detection in Online Transactions

End-to-end ML pipeline for detecting fraudulent digital payment transactions across UPI, cards, net banking, and wallets.

## Results

| Model | ROC-AUC | Notes |
|---|---|---|
| Logistic Regression | 0.7085 | Baseline |
| Random Forest | ~0.80+ | Best precision |
| Gradient Boosting | ~0.78+ | Best recall |

**Key finding:** Simultaneous device + location change multiplies fraud probability **6.2×** (6.94% → 42.78%).  
**Threshold optimisation at 0.22** → 100% fraud recall, ₹6.27M net benefit on 50K transactions.

## Features Engineered

- `composite_risk_score` — weighted sum of risk signals
- `device_location_risk` — simultaneous device + location change flag
- `amount_deviation` — deviation from account's historical average
- `high_velocity` — > 3 transactions in last hour
- `is_night` — transaction between 22:00 – 05:00
- `new_account` — account age < 30 days
- 4 encoded payment channel + auth method + merchant category dummies

## 4-Tier Action Framework

| Score Range | Action |
|---|---|
| ≥ 0.80 | 🔴 HARD BLOCK |
| 0.50 – 0.79 | 🟠 SOFT REVIEW |
| 0.22 – 0.49 | 🟡 OTP CHALLENGE |
| < 0.22 | 🟢 AUTO APPROVE |

## Project Structure

```
fraud-detection/
├── fraud_detection.py   # Feature engineering, model training & evaluation
├── app.py               # Streamlit web application
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python fraud_detection.py        # Train models, saves best_model.pkl
streamlit run app.py             # Launch interactive scoring engine
```

## Tech Stack

Python · Scikit-learn · Pandas · Matplotlib · Streamlit

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve
)
from sklearn.pipeline import Pipeline
import pickle
import warnings
warnings.filterwarnings('ignore')


# ─── Data Generation (replace with real data load) ───────────────────────────
def generate_synthetic_data(n=50000, seed=42):
    np.random.seed(seed)
    df = pd.DataFrame({
        'transaction_id':     np.arange(n),
        'amount':             np.random.exponential(scale=500, size=n).round(2),
        'hour':               np.random.randint(0, 24, size=n),
        'day_of_week':        np.random.randint(0, 7, size=n),
        'payment_channel':    np.random.choice(['UPI','card','net_banking','wallet'], n),
        'auth_method':        np.random.choice(['PIN','OTP','biometric','none'], n),
        'merchant_category':  np.random.choice(['retail','travel','food','electronics','other'], n),
        'device_changed':     np.random.binomial(1, 0.05, n),
        'location_changed':   np.random.binomial(1, 0.04, n),
        'velocity_1h':        np.random.poisson(lam=1.5, size=n),
        'avg_txn_amount':     np.random.exponential(scale=300, size=n).round(2),
        'account_age_days':   np.random.randint(1, 3650, size=n),
    })

    # Fraud label — rare event ~3%
    fraud_score = (
        0.3 * df['device_changed'] +
        0.3 * df['location_changed'] +
        0.2 * (df['amount'] > 2000).astype(int) +
        0.1 * (df['hour'] < 5).astype(int) +
        0.1 * (df['velocity_1h'] > 3).astype(int)
    )
    df['is_fraud'] = (fraud_score + np.random.normal(0, 0.05, n) > 0.5).astype(int)
    df['is_fraud'] = np.where(np.random.rand(n) < 0.027, 1, df['is_fraud'])
    df.loc[df['is_fraud'] == 1, 'is_fraud'] = 1

    return df


# ─── Feature Engineering ─────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()

    # Device + location risk flag
    df['device_location_risk'] = (df['device_changed'] & df['location_changed']).astype(int)

    # Amount deviation from account average
    df['amount_deviation'] = (df['amount'] - df['avg_txn_amount']) / (df['avg_txn_amount'] + 1)

    # Night-time flag
    df['is_night'] = ((df['hour'] < 5) | (df['hour'] > 22)).astype(int)

    # Composite Risk Score
    df['composite_risk_score'] = (
        df['device_changed'] * 0.3 +
        df['location_changed'] * 0.25 +
        df['device_location_risk'] * 0.2 +
        (df['amount_deviation'] > 2).astype(int) * 0.15 +
        (df['velocity_1h'] > 3).astype(int) * 0.1
    )

    # High velocity flag
    df['high_velocity'] = (df['velocity_1h'] > 3).astype(int)

    # Low account age
    df['new_account'] = (df['account_age_days'] < 30).astype(int)

    return df


def encode_categoricals(df):
    return pd.get_dummies(df, columns=['payment_channel', 'auth_method', 'merchant_category'])


# ─── Training ────────────────────────────────────────────────────────────────
def train_models(X_train, y_train):
    models = {
        'LogisticRegression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(class_weight='balanced', max_iter=500, random_state=42))
        ]),
        'RandomForest': RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, random_state=42
        ),
    }
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
    return models


# ─── Evaluation ──────────────────────────────────────────────────────────────
def evaluate_models(models, X_test, y_test, threshold=0.22):
    results = {}
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        pred  = (proba >= threshold).astype(int)
        results[name] = {
            'roc_auc':  roc_auc_score(y_test, proba),
            'report':   classification_report(y_test, pred),
            'proba':    proba,
            'pred':     pred,
        }
        print(f"\n{'='*50}")
        print(f"Model: {name}  |  ROC-AUC: {results[name]['roc_auc']:.4f}  |  Threshold: {threshold}")
        print(results[name]['report'])
    return results


def plot_roc_curves(results, y_test, save_path='roc_curves.png'):
    plt.figure(figsize=(8, 6))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r['proba'])
        plt.plot(fpr, tpr, label=f"{name} (AUC={r['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves — Fraud Detection Models')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curves saved to {save_path}")


# ─── Action Framework ────────────────────────────────────────────────────────
def assign_action(score):
    """4-tier operational decision framework."""
    if score >= 0.80:
        return 'HARD_BLOCK'
    elif score >= 0.50:
        return 'SOFT_REVIEW'
    elif score >= 0.22:
        return 'OTP_CHALLENGE'
    else:
        return 'AUTO_APPROVE'


# ─── Net Benefit ─────────────────────────────────────────────────────────────
def calculate_net_benefit(y_true, y_pred_proba, threshold,
                           avg_fraud_loss=5000, review_cost=50):
    pred = (y_pred_proba >= threshold).astype(int)
    cm   = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = cm.ravel()
    saved  = tp * avg_fraud_loss
    cost   = (tp + fp) * review_cost
    missed = fn * avg_fraud_loss
    net    = saved - cost - missed
    print(f"\nNet Benefit @ threshold={threshold}")
    print(f"  Frauds caught : {tp}  |  False alerts : {fp}  |  Missed : {fn}")
    print(f"  Savings  : ₹{saved:,.0f}")
    print(f"  Costs    : ₹{cost:,.0f}")
    print(f"  Missed   : ₹{missed:,.0f}")
    print(f"  NET      : ₹{net:,.0f}")
    return net


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Fraud Detection Pipeline ===\n")

    # 1. Data
    df = generate_synthetic_data()
    print(f"Dataset: {len(df):,} transactions | Fraud rate: {df['is_fraud'].mean()*100:.2f}%")

    # 2. Feature engineering
    df = engineer_features(df)
    df = encode_categoricals(df)

    # 3. Train/test split
    drop_cols = ['transaction_id', 'is_fraud', 'avg_txn_amount']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['is_fraud']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Train
    models = train_models(X_train, y_train)

    # 5. Evaluate with optimised threshold
    results = evaluate_models(models, X_test, y_test, threshold=0.22)

    # 6. Plot ROC curves
    plot_roc_curves(results, y_test)

    # 7. Net benefit for best model
    best_model_name = max(results, key=lambda k: results[k]['roc_auc'])
    print(f"\nBest model: {best_model_name}")
    calculate_net_benefit(y_test, results[best_model_name]['proba'], threshold=0.22)

    # 8. Serialize best model
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(models[best_model_name], f)
    print("\nModel saved as best_model.pkl")

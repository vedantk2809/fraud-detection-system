"""
Streamlit web app — Fraud Detection Scoring Engine
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
from fraud_detection import engineer_features, encode_categoricals, assign_action

st.set_page_config(page_title="Fraud Detection Engine", page_icon="🔒", layout="wide")

st.title("🔒 Fraud Detection Scoring Engine")
st.caption("Real-time transaction risk assessment | 4-tier action framework")

with st.sidebar:
    st.header("Transaction Details")
    amount          = st.number_input("Amount (₹)", min_value=1, max_value=100000, value=2500)
    hour            = st.slider("Hour of transaction", 0, 23, 14)
    day_of_week     = st.selectbox("Day", range(7), format_func=lambda x: ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][x])
    payment_channel = st.selectbox("Payment channel", ['UPI', 'card', 'net_banking', 'wallet'])
    auth_method     = st.selectbox("Auth method", ['PIN', 'OTP', 'biometric', 'none'])
    merchant_cat    = st.selectbox("Merchant category", ['retail', 'travel', 'food', 'electronics', 'other'])
    device_changed  = st.checkbox("Device changed")
    location_changed= st.checkbox("Location changed")
    velocity_1h     = st.number_input("Transactions in last hour", 0, 20, 1)
    avg_txn         = st.number_input("Avg past transaction (₹)", 100, 50000, 800)
    account_age     = st.number_input("Account age (days)", 1, 3650, 365)

    score_btn = st.button("Score Transaction", type="primary", use_container_width=True)

if score_btn:
    row = pd.DataFrame([{
        'amount': amount, 'hour': hour, 'day_of_week': day_of_week,
        'payment_channel': payment_channel, 'auth_method': auth_method,
        'merchant_category': merchant_cat, 'device_changed': int(device_changed),
        'location_changed': int(location_changed), 'velocity_1h': velocity_1h,
        'avg_txn_amount': avg_txn, 'account_age_days': account_age,
    }])
    row = engineer_features(row)
    row = encode_categoricals(row)

    try:
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)

        # Align columns
        X_cols = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else row.columns
        for c in X_cols:
            if c not in row.columns:
                row[c] = 0
        row = row[[c for c in X_cols if c in row.columns]]

        score  = model.predict_proba(row)[0, 1]
        action = assign_action(score)
    except FileNotFoundError:
        score  = float(row['composite_risk_score'].iloc[0])
        action = assign_action(score)

    col1, col2 = st.columns(2)
    with col1:
        color = {'HARD_BLOCK': '🔴', 'SOFT_REVIEW': '🟠', 'OTP_CHALLENGE': '🟡', 'AUTO_APPROVE': '🟢'}
        st.metric("Risk Score", f"{score:.3f}", f"Threshold 0.22")
        st.markdown(f"### {color[action]} Action: **{action.replace('_', ' ')}**")

    with col2:
        st.markdown("#### Risk flags")
        flags = {
            "Device changed":              device_changed,
            "Location changed":            location_changed,
            "Both device & location":      device_changed and location_changed,
            "High velocity (>3 txn/hr)":   velocity_1h > 3,
            "Night-time transaction":       hour < 5 or hour > 22,
            "Large amount (>₹2,000)":      amount > 2000,
        }
        for flag, triggered in flags.items():
            st.markdown(f"{'✅' if triggered else '⬜'} {flag}")
else:
    st.info("Fill in transaction details on the left and click **Score Transaction**.")

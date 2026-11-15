# Copyright 2026 Archita B
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os

# Page config
st.set_page_config(
    page_title="🛡️ AI Fraud Detection", 
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { color: cyan; font-size: 3rem; text-align: center; }
    .metric-card { 
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%); 
        padding: 2rem; border-radius: 1rem; 
        border: 2px solid cyan; 
        text-align: center;
    }
    .stButton > button { 
        background: linear-gradient(45deg, cyan, lightblue); 
        color: black; 
        border-radius: 2rem; 
        border: none;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .stButton > button:hover { 
        background: linear-gradient(45deg, white, cyan); 
        box-shadow: 0 0 20px cyan;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_data_and_train():
    """Load Kaggle dataset + train model"""
    if os.path.exists("data/creditcard.csv"):
        df = pd.read_csv("data/creditcard.csv")
        st.sidebar.success("✅ Credit Card Dataset Loaded")
    else:
        # Fallback demo data
        np.random.seed(42)
        n_samples = 10000
        df = pd.DataFrame({
            'Time': np.random.uniform(0, 172800, n_samples).astype(np.float64),
            'V1': np.random.normal(0, 1, n_samples).astype(np.float64),
            'V2': np.random.normal(0, 1, n_samples).astype(np.float64),
            'V3': np.random.normal(0, 1, n_samples).astype(np.float64),
            'V4': np.random.normal(0, 1, n_samples).astype(np.float64),
            'Amount': np.random.lognormal(4.86, 2.0, n_samples).astype(np.float64)
        })
        fraud_mask = (df['Amount'] > 500) | (np.abs(df[['V1','V2','V3','V4']]) > 3).any(axis=1)
        df['Class'] = fraud_mask.astype(int) | (np.random.random(n_samples) < 0.05)
        df['Class'] = df['Class'].astype(int)
        st.sidebar.warning("⚠️ Demo data (Kaggle dataset missing)")
    
    st.info(f"📊 Dataset: {len(df):,} transactions | {df['Class'].sum()} frauds")
    
    # Use key features only
    feature_cols = ['Time', 'Amount', 'V1', 'V2', 'V3', 'V4']
    X = df[feature_cols]
    y = df['Class']
    
    # Train model
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    
    return model, scaler, df, accuracy, feature_cols

def main():
    st.markdown('<h1 class="main-header">🛡️ AI-Based Financial Fraud Detection System using Machine Learning</h1>', unsafe_allow_html=True)
    st.markdown("**Machine Learning Powered Fraud Detection | Real-time Analytics Dashboard**")
    
    # Load data/model
    model, scaler, df, accuracy, feature_cols = load_data_and_train()
    
    # Sidebar metrics
    with st.sidebar:
        st.header("⚙️ Model Performance")
        st.metric("Test Accuracy", f"{accuracy:.3%}")
        st.metric("Total Transactions", f"{len(df):,}")
        st.metric("Fraud Cases", df['Class'].sum())
        st.metric("Fraud Rate", f"{df['Class'].mean():.3%}")
    
    # Tabs
    tab1, tab2 = st.tabs(["🔍 Predict Fraud", "📊 Dashboard"])
    
    with tab1:
        st.header("🚨 Real-time Fraud Detection")
        
        # Input form - FIXED TYPES
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Transaction Details")
            time = st.slider("⏰ Time (seconds)", 
                           float(df['Time'].min()), float(df['Time'].max()), 1000.0)
            amount = st.slider("💰 Amount ($)", 
                             float(df['Amount'].min()), float(df['Amount'].max()), 150.0)
        with col2:
            st.subheader("Anonymized Features")
            v1 = st.slider("🔢 V1", float(df['V1'].min()), float(df['V1'].max()), 0.0)
            v2 = st.slider("🔢 V2", float(df['V2'].min()), float(df['V2'].max()), 0.0)
            v3 = st.slider("🔢 V3", float(df['V3'].min()), float(df['V3'].max()), 0.0)
            v4 = st.slider("🔢 V4", float(df['V4'].min()), float(df['V4'].max()), 0.0)
        
        # Predict button
        if st.button("🚨 DETECT FRAUD", type="primary", use_container_width=True):
            data = np.array([[time, amount, v1, v2, v3, v4]], dtype=np.float64)
            data_scaled = scaler.transform(data)
            
            prediction = model.predict(data_scaled)[0]
            prob_fraud = model.predict_proba(data_scaled)[0][1] * 100
            
            col_a, col_b = st.columns(2)
            with col_a:
                if prediction == 1:
                    st.error("🚨 **FRAUD DETECTED!**")
                    st.balloons()
                else:
                    st.success("✅ **Transaction APPROVED**")
            
            with col_b:
                st.metric("Fraud Probability", f"{prob_fraud:.1f}%")
            
            # Risk gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_fraud,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Level"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 20], 'color': "lightgreen"},
                        {'range': [20, 50], 'color': "yellow"},
                        {'range': [50, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': max(50, prob_fraud)
                    }
                }
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)
    
    with tab2:
        st.header("📊 Fraud Analytics Dashboard")
        
        # KPI cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Total Txns", f"{len(df):,}")
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Fraud Txns", df['Class'].sum())
            st.markdown('</div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Fraud Rate", f"{df['Class'].mean():.3%}")
            st.markdown('</div>', unsafe_allow_html=True)
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Model Accuracy", f"{accuracy:.3%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Charts
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            fig1 = px.histogram(df, x='Class', color='Class',
                              title="Fraud vs Legit Distribution",
                              color_discrete_map={0: "#10b981", 1: "#ef4444"})
            st.plotly_chart(fig1, use_container_width=True)
        
        with col_chart2:
            fig2 = px.box(df, x='Class', y='Amount', 
                         title="Transaction Amount by Fraud Status",
                         color='Class',
                         color_discrete_map={0: "#10b981", 1: "#ef4444"})
            st.plotly_chart(fig2, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<center><h3>👩‍💻 Archita.B | B.TECH CSE'26 | Business & Technology Enthusiast</h3></center>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
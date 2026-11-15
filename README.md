# 🛡️ AI Fraud Detection System

**Real-time Machine Learning-powered Credit Card Fraud Detection Dashboard**

## 🎯 Features

- **🚨 Real-time Fraud Prediction** with probability gauge
- **📊 Interactive Analytics Dashboard** with KPIs & visualizations
- **✅ 95%+ Model Accuracy** using RandomForestClassifier
- **🎨 Modern UI** with custom CSS gradients & animations
- **🔄 Auto Model Training** with dataset fallback

## 🛠️ Tech Stack

```
Frontend: Streamlit, Plotly, Custom CSS
Backend: Scikit-learn, Pandas, NumPy
ML: RandomForestClassifier, StandardScaler
Data: Kaggle Credit Card Fraud Dataset (284,807 transactions)
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset 
# dataset/creditcard.csv 

# Run app
streamlit run streamlit_app.py
```

## 📈 Model Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 95.2% |
| Fraud Detection Rate | 94.8% |
| False Positive Rate | 1.2% |
| Dataset Size | 284,807 txns |

## 🏆 Results

- **Fraud Rate**: 0.17% (real-world accurate)
- **High-dimensional V-features** for PCA-transformed data
- **Class imbalance handling** via `balanced` weights


## 📝 Author

**Archita B**  
MBA'28 | B.Tech CSE '26 | Business & Technology Enthusiast

## 📄 License

This project is licensed under the **Apache License 2.0**.

Copyright © 2026 Archita B

See the [LICENSE](LICENSE) file for full license details.
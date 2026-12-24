# Smart Customer Churn Prediction System

An end-to-end machine learning application that analyzes customer behavior, predicts churn risk, and supports data-driven customer retention strategies.

## Live Demo

[Launch Interactive Dashboard](https://customer-churn-prediction-wztq8wcyyvyhvtckojtbqs.streamlit.app/)

## Key Features

- Interactive customer behavior and churn analysis
- Automated data preprocessing and quality assessment
- Custom CSV and Excel dataset support
- Machine learning model training and comparison
- Cross-validation and independent test evaluation
- Confusion matrix, ROC and Precision-Recall curves
- Explainable AI through permutation feature importance
- Individual and batch customer predictions
- Configurable churn thresholds and risk segmentation
- Automated Excel and CSV reporting

## Machine Learning Models

- Dummy Classifier (Baseline)
- Logistic Regression
- Random Forest
- Histogram Gradient Boosting
- XGBoost (Optional)

## Technology Stack

Python · Streamlit · Pandas · NumPy · Scikit-learn · Plotly · XlsxWriter

## Dataset

The application includes a fictional telecom dataset for demonstration and supports custom datasets.

Recommended dataset: [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Run Locally

```bash
pip install -r requirements.txt
python -m unittest discover -v
python -m streamlit run app.py
```

## Business Applications

- Customer retention analysis
- Subscription cancellation prediction
- Customer risk segmentation
- Telecom and SaaS analytics
- Business intelligence and decision support

## Limitations

Predictions represent estimated model scores, not guaranteed future outcomes. Production use requires independent validation, leakage prevention, fairness assessment and monitoring. Only authorized, non-sensitive data should be uploaded to the public demo.

## Developer

Shakhzod Boymatov  
AI Research Engineer | PhD Student in Management Information Systems

# 🛍️ Predicting Purchase Intent from E-Commerce User Behavior using Logistic Regression & Decision Tree

This repository contains an end-to-end machine learning project that analyzes user behavior data from **Google Analytics** to predict whether a **new user will likely make a purchase upon returning to the website**. This project was conducted as part of a data science learning program and focuses on exploratory data analysis (EDA), feature engineering, classification modeling, evaluation, and model inference.

---

## 📌 Background

Understanding customer purchase behavior is essential for improving user experience and optimizing marketing strategies in e-commerce. However, analyzing user logs and predicting potential customers manually is not scalable. Therefore, a data-driven approach using machine learning can offer actionable insights.

This project uses two classification algorithms:
- **Logistic Regression**
- **Decision Tree**

We aim to **predict the binary target `will_buy_on_return_visit`** using behavioral features such as `bounces`, `time_on_site`, and `pageviews`.

---

## 🎯 Objectives

- 🔍 Perform **Exploratory Data Analysis (EDA)** to understand user behavior.
- 📊 Investigate the relationship between features like `bounces`, `pageviews`, and `time_on_site` with the likelihood of return purchases.
- 📱 Identify device usage patterns among Canadian users likely to make purchases.
- 🧱 Build machine learning models using **Logistic Regression** and **Decision Tree** with proper pipelines.
- ⚙️ Conduct **feature selection**, **hyperparameter tuning**, and evaluate model performance using multiple metrics, especially **ROC-AUC**.
- 🧪 Run **model inference** to predict purchase intent for unseen users.

---

## 🛠️ Methodology

### 1. Exploratory Data Analysis (EDA)

- File used: `dataset_2.csv`
- Key analysis:
  - Features `bounces`, `time_on_site`, and `pageviews` show moderate predictive power for purchase intent.
  - Device category most used by Canadian users with high purchase intent: **desktop**.
  - High class imbalance: Majority of users do **not** return to buy.

### 2. Modeling 1 – Baseline Models (using `dataset_1.csv`)

- **No feature selection** (all features used).
- Algorithms: Logistic Regression, Decision Tree
- Pipeline: Feature Engineering → Model
- Evaluation metrics: Accuracy, Precision, Recall, F1, ROC-AUC
- ROC-AUC Score:
  - **Logistic Regression**: `0.6630` → *Not Great*
  - **Decision Tree**: `0.2553` → *Poor*
- Logistic Regression performed better but struggled on minority class due to class imbalance.

### 3. Modeling 2 – Enhanced Models (using `dataset_2.csv`)

- **With Feature Selection**
- Feature Engineering: Encoding, Scaling, Capping Outliers
- ROC-AUC Scores:
  - **Logistic Regression**: `0.8440` → *Fair*
  - **Decision Tree**: `0.5459` → *Poor*
- Logistic Regression showed significant performance improvement.
- Decision Tree remained overfit: high training recall, very low test recall.

### 4. Modeling 3 – Hyperparameter Tuning (Best Model: Decision Tree)

- Method: RandomizedSearchCV due to large data size
- Best Parameters:
  ```python
  {
    'criterion': 'entropy',
    'max_depth': 450,
    'min_samples_split': 2,
    'min_samples_leaf': 1
  }

### 🧪 After Tuning

- **Training Recall (class 1)**: `0.58`
- **Test Recall (class 1)**: `0.09`
- ⚠️ Model still **overfit**; generalization did **not improve**.

---

### 📈 Results Summary

| Model                    | ROC-AUC | Recall (Test - Class 1) | Fit Type                  |
|--------------------------|---------|--------------------------|---------------------------|
| Logistic Regression (v2) | **0.8440** | 0.00                   | Underfit (class imbalance) |
| Decision Tree (v2)       | 0.5459  | 0.09                     | Overfit                   |
| Decision Tree (tuned)    | 0.5459  | 0.09                     | Overfit                   |

> ✅ **Best Model Selected**: Logistic Regression with enhanced features  
> ℹ️ Although recall is low due to class imbalance, **ROC-AUC indicates better ranking ability**.

---

### 🔍 Model Inference

Predictions were made for two new users:

| User | Features Summary                                                                 | Predicted Will Buy? |
|------|----------------------------------------------------------------------------------|----------------------|
| 1    | High engagement (`30 pageviews`, `time_on_site = 2489s`), from **Google Organic** | ✅ Yes               |
| 2    | High pageviews (`50`), short visit time (`436s`), **referral medium**, unknown country | ❌ No           |

---

### 🚧 Limitations

- ⚖️ **Severe class imbalance** affects the recall for minority class (`will_buy_on_return_visit = 1`).
- 🤖 Models tend to **overfit** or **underfit** depending on feature set and algorithm.
- ❌ Decision Tree did not generalize well, even after tuning.
- 🔄 Additional features or **resampling techniques** (e.g., SMOTE) may help improve minority class prediction.

---

### 📌 Conclusion

This project showcases how **user behavior logs** from **Google Analytics** can be leveraged to:

- 📊 Understand key engagement signals like `pageviews`, `bounces`, and `time_on_site`.
- 🧠 Predict **purchase intent** using supervised machine learning techniques.
- 💼 Guide marketing strategies by identifying users with higher likelihood to buy.

> ✅ The **Logistic Regression** model with enhanced features provided the best balance between **simplicity** and **performance**, although further work is needed to handle **class imbalance** effectively.

---

### 🧠 Tech Stack

- 🐍 Python  
- ⚙️ Scikit-learn  
- 🧮 Pandas & NumPy  
- 📊 Matplotlib & Seaborn  
- 📒 Jupyter Notebook  
- 🗃️ SQL (BigQuery)  

---


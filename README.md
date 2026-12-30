# customer-churn-prediction

# Customer Churn Prediction

## 1. Project Overview

This project develops a machine learning solution to predict customer churn for a telecommunications company.

Customer churn occurs when customers discontinue their subscriptions or services. Identifying customers who are likely to leave can help organisations develop targeted retention strategies, improve customer experience and reduce customer attrition.

The project applies supervised machine learning techniques to historical customer data to identify patterns associated with churn and predict the likelihood of a customer leaving.

The primary objective is to develop, evaluate and interpret classification models that can support data-driven customer retention decisions.

## 2. Business Problem

Customer retention is an important consideration for subscription-based businesses. Acquiring new customers can be costly, making it important to understand and retain existing customers.

The business needs to answer the following questions:

- Which customers are more likely to churn?
- What customer characteristics are associated with churn?
- Which machine learning algorithms provide the most reliable predictions?
- How can predictive insights support customer retention strategies?

### Project Objectives

1. Explore and understand customer characteristics and churn patterns.
2. Assess data quality and prepare the dataset for modelling.
3. Perform feature engineering to improve predictive capability.
4. Develop and compare multiple classification algorithms.
5. Evaluate model performance using appropriate classification metrics.
6. Interpret model predictions and identify important churn indicators.
7. Translate analytical findings into actionable business recommendations.

## 3. Dataset

**Source:** [IBM Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset contains telecommunications customer information, including demographic characteristics, subscription details, services, payment methods and churn status.

The target variable is `Churn`, which indicates whether a customer has discontinued the service.

### Key Variables

| Variable | Description |
|---|---|
| customerID | Unique customer identifier |
| gender | Customer gender |
| SeniorCitizen | Whether the customer is a senior citizen |
| Partner | Whether the customer has a partner |
| Dependents | Whether the customer has dependants |
| tenure | Number of months the customer has stayed |
| PhoneService | Whether phone service is subscribed to |
| InternetService | Type of internet service |
| Contract | Customer contract type |
| MonthlyCharges | Monthly subscription charges |
| TotalCharges | Total charges accumulated |
| PaymentMethod | Customer payment method |
| Churn | Target variable |

The dataset will be assessed for missing values, duplicate records, inconsistent data types, invalid observations and potential data leakage before model development.

## 4. Methodology

The project follows a structured machine learning workflow.

### 4.1 Exploratory Data Analysis

- Examine dataset structure and variable distributions.
- Investigate missing values and duplicate records.
- Analyse customer churn distribution.
- Explore relationships between customer characteristics and churn.
- Identify potential outliers and unusual observations.

### 4.2 Data Preprocessing

- Remove or investigate duplicate records where appropriate.
- Handle missing and invalid values.
- Convert variables to appropriate data types.
- Encode categorical variables.
- Scale numerical variables where required.
- Split data into training and testing datasets.

Preprocessing operations will be incorporated into reproducible pipelines to reduce data leakage.

### 4.3 Feature Engineering

Investigate and develop useful predictive features, including:

- Customer tenure.
- Contract type.
- Monthly and total charges.
- Service subscription characteristics.
- Payment method.
- Customer service and support-related variables.

Feature selection will be guided by exploratory analysis, domain understanding and model evaluation.

### 4.4 Model Development

The following classification algorithms will be investigated:

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Interpretable baseline classifier |
| Decision Tree | Identify non-linear decision rules |
| Random Forest | Capture complex relationships through ensemble learning |
| XGBoost | Investigate gradient-boosted classification |

Logistic regression will initially serve as the baseline model.

Further experimentation will assess whether more complex models provide meaningful improvements.

### 4.5 Model Evaluation

Models will be evaluated using appropriate classification metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted churners who actually churn |
| Recall | Proportion of actual churners correctly identified |
| F1-score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish between churn and non-churn customers |

The evaluation will consider the business implications of false positives and false negatives.

Particular attention will be given to recall and precision because failing to identify customers who are likely to churn may result in missed retention opportunities, while excessive false positives may lead to unnecessary retention costs.

### 4.6 Model Interpretation

Model interpretation will investigate the variables contributing to churn predictions.

Potential techniques include:

- Logistic regression coefficients.
- Feature importance.
- SHAP (SHapley Additive exPlanations).
- Individual prediction explanations.

The analysis will distinguish between predictive associations and causal relationships.

## 5. Project Structure

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── data/
│   │   └── preprocessing.py
│   ├── features/
│   │   └── build_features.py
│   ├── models/
│   │   ├── train.py
│   │   └── evaluate.py
│   └── visualisation/
│       └── plots.py
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_features.py
│
├── models/
├── reports/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Technologies and Tools

The project will use the following technologies:

| Technology | Application |
|---|---|
| Python | Primary programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting |
| SHAP | Model explainability |
| Jupyter Notebook | Experimentation and analysis |
| Pytest | Automated testing |
| Git/GitHub | Version control and documentation |

## 7. Expected Deliverables

The completed project will include:

- Exploratory data analysis.
- Data quality assessment.
- Reproducible preprocessing pipeline.
- Feature engineering workflow.
- Multiple trained classification models.
- Model performance comparison.
- Model interpretation and visualisations.
- Business recommendations.
- Automated tests.
- Technical documentation.

## 8. Reproducibility and Installation

### Prerequisites

- Python 3.10 or later.
- Git.
- Jupyter Notebook or JupyterLab.

### Clone the repository

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git

cd customer-churn-prediction
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment.

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks directory and execute the notebooks in numerical order.

## 9. Limitations and Considerations

The project recognises several limitations:

- The dataset represents a particular telecommunications customer population and may not generalise to other industries.
- Historical customer behaviour may not reflect future behaviour.
- Class imbalance may affect model performance.
- Predictive associations do not establish causation.
- Model performance may change as customer behaviour and business conditions evolve.
- Retention decisions should consider intervention costs and expected customer value, not predicted churn probability alone.

The project will also consider the implications of using customer characteristics in predictive modelling, including fairness, privacy and responsible use of data.

## 10. Future Improvements

Potential extensions include:

- Hyperparameter optimisation.
- Advanced ensemble learning.
- SHAP-based model explanations.
- Model calibration and decision threshold optimisation.
- Cost-sensitive classification.
- Customer lifetime value integration.
- Model deployment using FastAPI.
- Experiment tracking using MLflow.
- Containerisation using Docker.
- Automated testing and CI/CD.

## 11. Project Status

**Status:** In progress

This project is part of a six-month Machine Learning and Data Science development programme focused on building practical machine learning and engineering capabilities.

The objective is to demonstrate the complete machine learning lifecycle, from problem definition and data preparation through model development, evaluation and interpretation.

---

## Author

**[Alani Odunlami]**

Machine Learning | Data Science | Statistical Modelling | Data Engineering

[GitHub Profile](https://github.com/<your-username>)

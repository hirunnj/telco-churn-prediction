# Telco Customer Churn Prediction 

Binary classification to predict if a telecom customer will churn, using
KNN, Logistic Regression and Random Forest (scikit-learn).

## Files
- `churn_analysis.ipynb` - main notebook (EDA, preprocessing, models, tuning, evaluation, fairness check)
- `churn_analysis.py` - the same code as a plain Python script
- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` - Telco Customer Churn dataset (IBM sample data, from Kaggle)
- `figures/` - all plots used in the report

## How to run
1. Install the libraries: `pip install -r requirements.txt`
2. Open `churn_analysis.ipynb` in Jupyter or Google Colab and run all cells.
   (In Colab, upload the `data` folder and create an empty `figures` folder first.)

The random seed is 42, so the results can be repeated.

## Dataset
Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
7043 customers, 21 columns, target column `Churn` (Yes or No).

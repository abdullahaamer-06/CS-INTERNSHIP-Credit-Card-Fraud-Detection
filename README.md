# Credit Card Fraud Detection

Train a classification model to detect fraudulent credit card transactions using transaction amount, time, and anonymized features.

## Setup
1) Create and activate a virtual environment.
2) Install dependencies:

   pip install -r requirements.txt

## Data
Place your dataset at data/creditcard (or data/creditcard.csv) or pass a custom path using --data-path.
The default target column is is_fraud (override with --target-col).

## Train
Run the training script:

   python -m src.train --data-path data/creditcard.csv --target-col is_fraud --model logreg

Optional flags:
- --model rf
- --class-weight balanced|none
- --smote
- --rf-estimators 100
- --rf-max-depth 12
- --rf-min-samples-leaf 2

## Output
The script prints precision, recall, F1, confusion matrix, ROC-AUC, and PR-AUC on the test split.

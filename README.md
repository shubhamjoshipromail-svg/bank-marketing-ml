# Bank Marketing — Term Deposit Propensity

Predicting whether a client of a Portuguese bank subscribes to a term deposit,
from the UCI Bank Marketing dataset. A team entry for the M4 Final Hackathon
(Practical Machine Learning). Scored on ROC-AUC against held-out Kaggle labels.

**Data:** 37,211 training rows, 8,000 test rows, 16 features. The target is
imbalanced at roughly 88/12.

**Result:** best submission scored **ROC-AUC 0.7930**, from a manually tuned
LightGBM model — which beat both the stacked ensemble and H2O AutoML.

## Approach

Label encoding, log transforms on skewed features, and standard scaling; a
baseline comparison of LightGBM, XGBoost, Random Forest, and logistic regression
under 5-fold stratified CV; RFECV for feature selection; learning curves to
diagnose the bias-variance tradeoff; Optuna for Bayesian hyperparameter search on
the three boosted models; then stacking and weighted soft voting, and H2O AutoML
as a final benchmark.

Imbalance is handled with `scale_pos_weight` and CatBoost's balanced class
weights rather than by resampling. Preprocessing and feature selection run inside
the CV folds to avoid leakage.

## Running it

Open `M4 Final Final.ipynb` and run top to bottom. Needs `lightgbm`, `xgboost`,
`catboost`, `optuna`, `h2o`, `scikit-learn`, `pandas`, `seaborn`. The dataset
files are not committed — supply the hackathon train/test CSVs.

## Limitations

Single notebook, no packaged pipeline, no saved model artifact, and no
requirements file. Every ensemble attempt overfit relative to the tuned single
model; that ceiling was never broken.

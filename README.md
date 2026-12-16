# Which bank customers should you call first?

**A model that ranks a bank's customers by how likely they are to open a term deposit, so a sales team can call the best prospects first.** 7th of 59 in a graduate machine-learning competition at Johns Hopkins.

[Open the notebook](M4%20Final%20Final.ipynb) · Data: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## The problem

Only about 12% of the 37,211 customers in the training data said yes. A model that always answers "no" is 88% accurate and no use to anyone, so everything here is scored on ROC-AUC: how well the model ranks likely buyers above unlikely ones. 0.5 is a coin flip and 1.0 is perfect.

## What worked

| Approach | Cross-validation | Kaggle leaderboard |
|---|---:|---:|
| **One tuned LightGBM** | 0.7994 | **0.7930** |
| Three models stacked | 0.8007 | 0.7925 |
| Three models averaged | about 0.799 | 0.7925 |
| H2O AutoML, 10 minutes | 0.7973 | 0.7921 |

These are the scores recorded in the notebook.

**The simplest model won.** Stacking three models scored higher in cross-validation and lower on data it hadn't seen, so the single model was the final pick.

## How it was built

1. **Clean the inputs.** Log transforms on the skewed columns, such as account balance and days since last contact.
2. **Handle the imbalance.** Positive cases are weighted 7.55 times, to match the 88/12 split.
3. **Compare four models** on the same five stratified folds: LightGBM, XGBoost, random forest and logistic regression.
4. **Drop what doesn't help.** Recursive feature elimination kept 14 of 15 features.
5. **Tune** with Optuna, then test whether ensembles or AutoML could beat the result. They didn't.

**Built with** Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, Optuna and H2O.

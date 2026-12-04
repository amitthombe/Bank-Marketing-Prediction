# Portuguese Bank Marketing: Term Deposit Subscription Prediction

Machine learning project that predicts whether a bank client will subscribe to a term deposit after a direct phone-marketing call, using the Portuguese Bank Marketing dataset.

## Problem Statement

A Portuguese bank ran direct phone-call campaigns (May 2008 to November 2010) to promote term deposits among existing customers. The goal is to classify each client as **subscribed (`yes`) or not subscribed (`no`)**, so that marketing effort can be focused on the clients most likely to say yes.

## Dataset

- **Source:** UCI Bank Marketing dataset (`[add file name, e.g. bank-additional-full.csv]`)
- **Size:** about 41,000 rows (32,950 train / 8,238 test after an 80/20 split)
- **Target:** `y`, whether the client subscribed to a term deposit
- **Class balance:** heavily imbalanced, with far fewer "yes" than "no" clients

| Group | Features |
|---|---|
| Client profile | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` |
| Last contact | `contact`, `month`, `day_of_week`, `duration` |
| Campaign history | `campaign`, `pdays`, `previous`, `poutcome` |
| Economic context | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |

> **Note on `duration`:** the dataset authors warn that call duration is only known after the call ends, so it should be dropped for a realistic predictive model. See [Limitations](#limitations).

## Approach

1. **Exploratory data analysis:** automated profiling with Sweetviz plus manual analysis of each feature.
2. **Outlier handling:** IQR method for `age`. Features with heavy or meaningful outliers (`duration`, `campaign`, `pdays`, `previous`) were left unchanged.
3. **Encoding:** frequency encoding for categorical variables.
4. **Scaling:** `MinMaxScaler`.
5. **Class imbalance:** SMOTE oversampling on the training set.
6. **Modelling:** Logistic Regression, SVM, Random Forest, Random Forest with hyperparameter tuning (`RandomizedSearchCV`), and a neural network (`MLPClassifier`).

## Results (test set)

| Model | Test accuracy |
|---|---|
| SVM (`SVC`) | 90.23% |
| Random Forest (default, SMOTE) | 90.98% |
| MLP neural network (hidden layers 60, 3) | 91.16% |
| **Random Forest (tuned with RandomizedSearchCV)** | **91.65%** |

Best Random Forest parameters: `n_estimators=1366`, `max_depth=100`, `min_samples_split=3`, `min_samples_leaf=3`, `max_features='log2'`.

Because the classes are imbalanced, accuracy alone is misleading. Per-class precision, recall, F1 and confusion matrices for each model are in the notebook.

## Limitations

- `duration` was kept as an input feature. It gives a benchmark-style score but would not be available before a real call, so a deployable model should be retrained without it.
- The untuned Random Forest reaches 100% training accuracy against about 91% test accuracy, which indicates overfitting.

## Tech Stack

Python 3.11, pandas, NumPy, Matplotlib, Seaborn, Sweetviz, scikit-learn, imbalanced-learn

## How to Run

```bash
git clone https://github.com/amitthombe/Bank-Marketing-Prediction.git
cd Bank-Marketing-Prediction
pip install pandas numpy matplotlib seaborn sweetviz scikit-learn imbalanced-learn jupyter
jupyter notebook "Portuges_Bank (1).ipynb"
```

Place the dataset CSV in the project folder and update the file path in the first data-loading cell if needed.

Place the dataset CSV in the project folder and update the file path in the first data-loading cell if needed.

## Repository Structure

```
.
├── Portuges_Bank (1).ipynb   # full analysis and modelling notebook
└── README.md
```

## Future Improvements

- Retrain without `duration` for a realistic, deployable model
- Compare models on recall and F1 for the "yes" class, not only accuracy
- Add feature importance and SHAP analysis
- Try gradient boosting (XGBoost, LightGBM)

## Author

Amit Thombe | [GitHub](https://github.com/amitthombe)


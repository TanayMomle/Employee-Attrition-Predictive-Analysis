# Model Report - Employee Attrition Prediction

Author: Tanay Momle
Notebook: `notebook/Employee_Attrition_Analysis.ipynb`

## Project Overview

The aim of this project was to predict whether an employee is likely to leave the company
using the IBM HR Analytics dataset. It is a binary classification problem with `Attrition`
(Yes / No) as the target. Four classification models were compared and the best one was
tuned and saved.

## Dataset Summary

- 1470 rows and 35 columns, one row per employee
- No missing values and no duplicate rows
- 26 numerical columns and 9 text columns
- Target is imbalanced: 1233 stayed (83.88%) and 237 left (16.12%)

Because of this imbalance, accuracy was not used as the deciding metric. A model predicting
"No" for everyone would already reach about 84% accuracy.

## Preprocessing Summary

Four columns were removed:

| Column | Reason |
|---|---|
| EmployeeCount | same value (1) in every row |
| StandardHours | same value (80) in every row |
| Over18 | every employee is 'Y' |
| EmployeeNumber | employee id, no predictive value |

The target was mapped to 1 (left) and 0 (stayed). The 7 remaining text columns were one-hot
encoded with `pd.get_dummies(drop_first=True)`, which turned 30 features into 44. The
numerical columns were left as they were, since columns like `JobSatisfaction` and
`Education` are already ordered ratings. After preprocessing the feature matrix was
1470 x 44, fully numeric, with no missing values.

Scaling was not applied to the whole dataset. It is applied only inside the Logistic
Regression pipeline so that the scaler is fitted on the training data alone.

## Feature Selection Summary

**Correlation** - seven pairs crossed 0.7, the strongest being JobLevel with MonthlyIncome
(0.95), TotalWorkingYears with JobLevel (0.78) and MonthlyIncome (0.77), PercentSalaryHike
with PerformanceRating (0.77), and the YearsAtCompany / YearsInCurrentRole /
YearsWithCurrManager group (0.71 to 0.77).

**Random Forest importance** - a temporary Random Forest was used only for ranking. The top
features were MonthlyIncome, Age, DailyRate, OverTime_Yes, MonthlyRate and TotalWorkingYears.
OverTime_Yes being the highest ranked categorical feature matches the EDA.

No features were finally dropped. The correlated pairs were kept because tree models handle
them well, and rate columns like DailyRate and MonthlyRate rank high mainly because they have
many unique values, which is a known bias of impurity based importance.

## Models Compared

All models used `random_state=42` and were tested on the same stratified 80/20 split
(1176 train rows, 294 test rows).

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8605 | 0.6154 | 0.3404 | 0.4384 | 0.8079 |
| Random Forest | 0.8265 | 0.3333 | 0.0851 | 0.1356 | 0.8009 |
| Gradient Boosting | 0.8503 | 0.5882 | 0.2128 | 0.3125 | 0.7941 |
| Decision Tree | 0.8333 | 0.4444 | 0.1702 | 0.2462 | 0.6594 |

Logistic Regression was the best on ROC-AUC and also had the highest F1. Random Forest was
close on AUC but its recall of 0.085 means it was almost always predicting "Stayed", so it is
not usable as it is.

## Hyperparameter Tuning

GridSearchCV was run only on the best model, with 5-fold stratified cross validation and
`scoring="roc_auc"`.

- Grid: `C` in [0.01, 0.1, 1, 10] and `solver` in [liblinear, lbfgs] - 8 combinations
- Best parameters: `C=0.1`, `solver='lbfgs'`
- Best cross-validation ROC-AUC: 0.8398

| | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Before tuning | 0.8605 | 0.6154 | 0.3404 | 0.4384 | 0.8079 |
| After tuning | 0.8639 | 0.6400 | 0.3404 | 0.4444 | 0.8086 |

The gain is small. A lower C means stronger regularisation which helps slightly on a small
dataset, but tuning by itself cannot fix the class imbalance - recall did not move at all.

## Final Results

The final model is a pipeline of StandardScaler + Logistic Regression (`C=0.1`,
`solver='lbfgs'`), saved as `models/best_model.pkl` using joblib.

- Accuracy: 0.8639
- Precision: 0.6400
- Recall: 0.3404
- F1 Score: 0.4444
- ROC-AUC: 0.8086

Confusion matrix on the test set:

| | Predicted Stayed | Predicted Left |
|---|---|---|
| **Actually Stayed** | 238 | 9 |
| **Actually Left** | 31 | 16 |

So out of 47 employees who actually left, 16 were caught and 31 were missed, with 9 false
alarms.

## Business Insights

Overtime turned out to be the strongest single factor. 30.5% of the employees doing overtime
left, against 10.4% of the ones who did not, and travel follows the same idea - frequent
travellers left at 24.9% while non travellers were at 8%.

Job role separates people far better than department does. Sales Representatives left at
39.8%, whereas Research Directors (2.5%) and Managers (4.9%) almost never left; by department
the worst was Sales at 20.6%, which is not nearly as sharp a difference. Pay and tenure point
the same way, since employees who left had a median income of 3,202 against 5,204 and had been
in the company 3 years against 6. The satisfaction ratings do carry some signal - the least
satisfied group left at 22.8% against 11.3% for the most satisfied - but on their own they are
weaker than the rest.

Out of all of this, overtime and travel are the two the company can actually do something
about, so those would be the first places to look.

## Limitations

The data is fictional, so the patterns in it need not match a real company, and 1470 rows with
237 positive cases is a small base to learn from. It is also a single snapshot, so nothing
about how an employee's salary, role or ratings changed over time is available.

The biggest weakness is recall. At 0.34 the model catches roughly one in three of the people
who actually leave, and for HR that is the wrong side to be weak on. Part of this is simply
that no class balancing was applied, so all four models lean towards the majority class.

## Future Scope

- Apply SMOTE or `class_weight="balanced"` to improve recall.
- Tune the classification threshold instead of leaving it at 0.5, since the ROC-AUC of 0.81
  shows the ranking is reasonable even when the default cut-off is not.
- Try XGBoost or LightGBM and compare with the current models.
- Use SHAP values so that individual predictions can be explained to HR.
- Build a small Streamlit form on top of `best_model.pkl` for quick predictions.

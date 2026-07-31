# Predictive Analysis of Employee Attrition Using Machine Learning

## Project Overview

This project uses the IBM HR Analytics Employee Attrition dataset to predict whether an
employee is likely to leave the company. It is a binary classification problem where the
target column is `Attrition` (Yes / No).

I am building this project in phases as part of my internship work. The idea is to go
step by step - first set up the project properly, then explore the data, then clean it,
and finally try out different classification models and compare them.

## Problem Statement

Employees leaving a company is expensive. The company loses experience, has to spend money
on hiring and training again, and the remaining team members usually get more workload.
HR teams often find out about attrition only after the resignation letter arrives.

If we can look at the data a company already has (age, salary, overtime, job role,
satisfaction ratings, years at company, etc.) and predict which employees are at risk of
leaving, HR can act earlier. The goal here is to build a model that classifies an employee
as likely to leave or likely to stay, and to also understand which factors matter the most.

## Objectives

- Understand the structure of the IBM HR Attrition dataset
- Perform exploratory data analysis to find patterns related to attrition
- Clean and preprocess the data (encoding, scaling, handling class imbalance)
- Select the features that actually contribute to prediction
- Build and train multiple classification models
- Compare the models using accuracy, precision, recall, F1-score and ROC-AUC
- Tune the best performing model and save it for reuse
- Note down the main factors that seem to drive attrition

## Dataset Description

**Name:** IBM HR Analytics Employee Attrition & Performance
**Source:** Kaggle - https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
**File:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`
**Size:** 1470 rows, 35 columns

This is a fictional dataset created by IBM data scientists. Each row is one employee.

Target column:

| Column | Description |
|---|---|
| Attrition | Whether the employee left the company (Yes / No) |

Some of the important feature columns:

| Column | Description |
|---|---|
| Age | Age of the employee |
| BusinessTravel | How frequently the employee travels for work |
| Department | Department the employee works in |
| DistanceFromHome | Distance between home and office |
| EducationField | Field of education |
| EnvironmentSatisfaction | Rating of work environment (1-4) |
| JobRole | Job title of the employee |
| JobSatisfaction | Job satisfaction rating (1-4) |
| MaritalStatus | Single / Married / Divorced |
| MonthlyIncome | Monthly salary |
| NumCompaniesWorked | Number of companies worked at before |
| OverTime | Whether the employee works overtime (Yes / No) |
| PercentSalaryHike | Percentage increase in last salary hike |
| StockOptionLevel | Stock option level (0-3) |
| TotalWorkingYears | Total years of work experience |
| WorkLifeBalance | Work life balance rating (1-4) |
| YearsAtCompany | Years spent in the current company |
| YearsSinceLastPromotion | Years since the last promotion |

Columns like `EmployeeCount`, `Over18` and `StandardHours` have the same value for every
row, and `EmployeeNumber` is just an ID, so these will most likely be dropped later.

One thing to note: the dataset is imbalanced. Only around 16% of the employees have
`Attrition = Yes`, so accuracy alone will not be a good measure here.

## Folder Structure

```
Employee-Attrition-Predictive-Analysis/
│
├── data/                 # dataset csv file
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── notebook/             # jupyter notebook with all the analysis
│   └── Employee_Attrition_Analysis.ipynb
├── models/               # saved model
│   └── best_model.pkl    # tuned logistic regression pipeline (not pushed to git)
├── reports/              # written observations and results
│   └── model_report.md
├── images/               # plots exported from the notebook
├── README.md
├── requirements.txt
└── LICENSE
```

## Technologies Used

- Python 3
- Jupyter Notebook
- pandas, numpy - data handling
- matplotlib, seaborn - visualisation
- scikit-learn - preprocessing, models, GridSearchCV and the evaluation metrics
- imbalanced-learn - kept for handling the class imbalance in the future work
- joblib - saving the trained model

### Algorithms used

- Logistic Regression (with StandardScaler inside a pipeline)
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

### Evaluation metrics

Accuracy, Precision, Recall, F1 Score and ROC-AUC, along with the confusion matrix and the
classification report. Since the data is imbalanced, the model was finally picked on ROC-AUC
and F1 rather than accuracy.

## Project Workflow

1. Load the dataset and check its shape, data types and missing values
2. Exploratory data analysis - univariate and bivariate analysis against attrition
3. Data preprocessing - drop the 4 useless columns and one-hot encode the 7 text columns
   (30 features become 44)
4. Feature selection - correlation check and Random Forest feature importance
5. Train-test split - 80/20, stratified, `random_state=42`
6. Model building - Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
7. Model evaluation - confusion matrix, classification report, ROC-AUC
8. Compare all the models in one table and pick the best on ROC-AUC
9. Hyperparameter tuning on the best model using GridSearchCV (5-fold stratified CV)
10. Save the final model as `models/best_model.pkl`
11. Write down the conclusion and future scope

## Installation

1. Clone the repository

```bash
git clone https://github.com/TanayMomle/Employee-Attrition-Predictive-Analysis.git
cd Employee-Attrition-Predictive-Analysis
```

2. Create a virtual environment (optional but better)

```bash
python -m venv venv
venv\Scripts\activate        # on Windows
source venv/bin/activate     # on macOS / Linux
```

3. Install the required packages

```bash
pip install -r requirements.txt
```

4. The dataset CSV is kept inside the `data/` folder and is committed along with the code,
so nothing extra needs to be downloaded:

```
data/WA_Fn-UseC_-HR-Employee-Attrition.csv
```

From the notebook it is read as `../data/WA_Fn-UseC_-HR-Employee-Attrition.csv`.
If the file is missing for some reason, it can be downloaded again from the Kaggle link
given above.

5. Start Jupyter Notebook

```bash
jupyter notebook
```

and open `notebook/Employee_Attrition_Analysis.ipynb`.

## Results

All four models were tested on the same 294 row test set.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8605 | 0.6154 | 0.3404 | 0.4384 | 0.8079 |
| Gradient Boosting | 0.8503 | 0.5882 | 0.2128 | 0.3125 | 0.7941 |
| Random Forest | 0.8265 | 0.3333 | 0.0851 | 0.1356 | 0.8009 |
| Decision Tree | 0.8333 | 0.4444 | 0.1702 | 0.2462 | 0.6594 |

Logistic Regression was the best on ROC-AUC, so it was tuned with GridSearchCV. The best
parameters were `C=0.1` and `solver='lbfgs'` with a cross validation ROC-AUC of 0.8398.

**Final tuned model:** Accuracy 0.8639, Precision 0.6400, Recall 0.3404, F1 0.4444,
ROC-AUC 0.8086.

The main things that came out of the analysis were that overtime, frequent business travel,
junior job roles, low salary and fewer years in the company are linked with higher attrition.
The weak point of the model is recall - it still misses about two out of three employees who
actually leave, mostly because only 16% of the data belongs to that class. A detailed writeup
is in [reports/model_report.md](reports/model_report.md).

## Future Phases

All six phases planned for this project are complete.

- **Phase 1** - Project setup, folder structure, README, requirements, empty notebook (done)
- **Phase 2** - Loading the dataset and basic understanding (done)
- **Phase 3** - Exploratory data analysis (done)
- **Phase 4** - Data preprocessing and feature selection (done)
- **Phase 5** - Train-test split, model building and evaluation (done)
- **Phase 6** - Hyperparameter tuning, saving the model and conclusions (done)

The next things I want to try are SMOTE or class weights to improve recall, threshold tuning
instead of the default 0.5, and a small Streamlit app on top of the saved model so that the
prediction can be tried out through a simple form.

## Author

**Tanay Momle**
B.Tech Computer Science (Data Science)

This project is being developed as part of my internship work.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

The dataset belongs to IBM and is available publicly on Kaggle for learning purposes.

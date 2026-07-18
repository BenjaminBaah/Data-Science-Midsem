# Titanic Survival Analysis — BCS 404 Data Science Project

Exploratory Data Analysis, Statistical Analysis and Machine Learning on the
Kaggle Titanic dataset, submitted for **BCS 404: Introduction to Data Science
with Python**, Accra Technical University.

- **Student:** Benjamin Baah
- **Index Number:** 01250572B
- **Lecturer:** Dr. Joseph Dadzie
- **Academic Year:** 2025/2026, Second Semester

## Project overview

The project applies the full data-science workflow to the Titanic passenger
data to predict which passengers survived the disaster. It covers data
acquisition, cleaning, visualisation, statistical analysis, a Logistic
Regression classifier, and a written discussion of the findings.

## Repository structure

```
titanic_project/
├── data/
│   ├── train.csv               # Raw Kaggle Titanic training data
│   └── titanic_cleaned.csv     # Cleaned dataset produced by the pipeline
├── notebook/
│   └── titanic_project.ipynb   # Executed Jupyter notebook (all tasks)
├── scripts/
│   └── titanic_analysis.py     # Standalone analysis script (reproduces everything)
├── figures/                    # All generated figures (PNG)
├── report/
│   ├── Titanic_Project_Report_Christopher_Anaman.docx
│   └── Titanic_Project_Report_Christopher_Anaman.pdf
└── README.md
```

## How to run

1. Install the requirements:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
2. Run the analysis script (regenerates figures, cleaned data and printed results):
   ```bash
   python scripts/titanic_analysis.py
   ```
3. Or open the notebook and run all cells:
   ```bash
   jupyter notebook notebook/titanic_project.ipynb
   ```

## Methods

- **Cleaning:** Age imputed with the median within each `Pclass` × `Sex` group;
  `Embarked` filled with the mode; `Cabin` dropped (≈77% missing); duplicates
  checked (none found).
- **Visualisation:** histogram, bar chart, boxplot, scatter plot, correlation
  heatmap and pairplot (Matplotlib / Seaborn).
- **Statistics:** descriptive statistics, frequency distributions, and a Pearson
  correlation matrix.
- **Machine learning:** Logistic Regression on `Pclass`, `Sex`, `Age`, `SibSp`,
  `Parch`, `Fare`, `Embarked`; 80/20 stratified split; features standardised.

## Key results

| Item                           | Result                          |
| ------------------------------ | ------------------------------- |
| Dataset shape                  | 839 rows × 12 columns           |
| Overall survival rate          | 38.5%                           |
| Survival by sex                | Female 74.4% vs Male 19.2%      |
| Survival by class              | 1st 61.6%, 2nd 48.0%, 3rd 24.8% |
| Strongest positive correlation | SibSp & Parch (r = +0.42)       |
| Strongest negative correlation | Pclass & Fare (r = −0.56)       |
| Model test accuracy            | 79.8% (baseline ≈ 61%)          |

## Tools

Python 3, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn.

## Data source

Titanic dataset from the Kaggle competition
"Titanic - Machine Learning from Disaster":
https://www.kaggle.com/competitions/titanic/data

## Academic integrity

This repository is the author's own work, produced for BCS 404. Third-party
libraries and the dataset source are acknowledged above and in the report's
references.

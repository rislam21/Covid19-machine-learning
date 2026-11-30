# COVID-19 Machine Learning: Classification and Regression

Final project for **Introduction to AI** (Turku University of Applied Sciences, autumn 2023), using the **Johns Hopkins University COVID-19 daily reports for August 2020**:

- **Part A – Classification:** predict whether a location has a *High* or *Low* case fatality rate (CFR)
- **Part B – Regression:** predict the number of deaths in a location

![Total deaths by country and CFR distribution](images/eda_deaths_and_cfr.png)

## Results at a glance

| Task | Best model | Result |
|---|---|---|
| **Classification** (High vs Low CFR) | Random Forest | **87% accuracy · ROC-AUC 0.94** on unseen locations (baseline 76%) |
| **Regression** (deaths per location) | Random Forest Regression | **R² 0.91** (log scale) · median error ≈ **4 deaths** |

## Data

- **Source:** [CSSEGISandData/COVID-19](https://github.com/CSSEGISandData/COVID-19/tree/master/csse_covid_19_data/csse_covid_19_daily_reports), 31 daily report files (`08-01-2020.csv` … `08-31-2020.csv`)
- **Size:** 123,418 location-day rows. After cleaning, 121,289 rows covering 3,930 locations in 187 countries/regions
- **Columns used:** confirmed cases, deaths, recovered, incidence rate, latitude/longitude, country/region

## Part A – Classification

| Step | What was done |
|---|---|
| Load | Combine the 31 August 2020 daily reports |
| Feature engineering | Recalculate `CFR = Deaths / Confirmed × 100`. Remove rows with 0 cases or impossible values (deaths > cases) |
| Target | **High CFR** = CFR above the minimum (0%, so at least one death), **Low CFR** = no deaths. Split 77% / 23% |
| Avoid data leakage | Exclude `Deaths`, `Active` and `CFR` from the features, since the target can be calculated from them |
| Split | **Grouped by location** (80/20), so the test set contains only locations the model has never seen |
| Preprocessing | Median imputation, standard scaling, one-hot encoding of country |
| Models | Baseline (most frequent class), Logistic Regression, Random Forest |

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Baseline (always "High CFR") | 0.762 | 0.500 |
| Logistic Regression | 0.747 | 0.870 |
| **Random Forest** | **0.872** | **0.935** |

<p align="center">
  <img src="images/confusion_matrix.png" width="40%" alt="Confusion matrix of the Random Forest classifier">
  <img src="images/feature_importance.png" width="55%" alt="Most important features of the Random Forest classifier">
</p>

**Findings**
- Accuracy alone is misleading: always predicting "High CFR" already gives 76%. Logistic Regression ranks locations well (ROC-AUC 0.87), but its accuracy is just below that baseline.
- **Random Forest** clearly performs best, at 87% accuracy and 0.94 ROC-AUC.
- **Confirmed cases** is the most important feature (about 40% of the importance), followed by location and incidence rate.

## Part B – Regression

- **Target:** deaths per location on **31 August 2020** (one row per location, 3,924 locations)
- **Features:** confirmed cases (log), incidence rate, latitude/longitude, country
- Deaths range from 0 to over 50,000, so the models predict **log(1 + deaths)**, and the predictions are converted back to death counts

| Model | R² (log scale) | MAE (deaths) | Median abs. error |
|---|---:|---:|---:|
| Linear Regression | 0.831 | 166.7 | 5.2 |
| **Random Forest Regression** | **0.905** | **140.1** | **4.1** |

<img src="images/regression_predicted_vs_actual.png" width="450" alt="Predicted vs actual deaths">

Most predictions lie close to the perfect-prediction line. Errors are larger for the few locations with very high death counts.

## About this version

This is a **revised version** of the course submission. The original notebook had four problems, which were fixed here:

1. **Wrong files:** it loaded every file starting with `08`, which also included August 2021 and August 2022. Now only August 2020 is loaded.
2. **Target with one class:** the threshold used `>=` the minimum CFR, so every row became "High CFR". Now `>` is used.
3. **Training crashed:** one-hot encoding text columns such as `Combined_Key` needed 15 GB of memory. Identifier columns are now excluded, and the split is grouped by location.
4. **Hypothetical data:** Part B used randomly generated data. It now uses the real JHU data.

## Repository structure

```
notebooks/
  covid_ml_project.ipynb   full project with outputs (Part A + Part B)
images/                    charts used in this README
requirements.txt
```

## How to run

```bash
git clone https://github.com/rislam21/covid19-machine-learning.git
cd covid19-machine-learning
pip install -r requirements.txt
cd notebooks
jupyter notebook covid_ml_project.ipynb
```

The notebook downloads the 31 daily reports directly from the JHU GitHub repository. To work offline, put the CSV files in `data/csse_covid_19_daily_reports/` and they'll be used instead.

## Tools

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

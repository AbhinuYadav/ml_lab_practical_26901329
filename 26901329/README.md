# Machine Learning Laboratory Examination — Roll Number `26201329`

**Institution:** Dr. B. R. Ambedkar National Institute of Technology (NIT) Jalandhar  
**Program:** M.Tech Artificial Intelligence (2026 Batch)

---

## Repository Structure

```text
your-repo-name/
└── 26201329/
    ├── easy.ipynb
    ├── moderate.ipynb
    ├── hard.ipynb
    ├── README.md
    └── requirements.txt
```

---

## Exam Rules, Anti-Leakage Protocol & Data Choices

Every notebook follows a reproducible **80:20 train/test split** (`random_state=42`) and strict anti-leakage rules:

* **Allowed Stack:** Python with NumPy, Pandas, Matplotlib, Seaborn, and Scikit-learn (`sklearn` used for supporting utilities/benchmarking alongside NumPy/Python implementations).
* **Train/Test Split & Leakage Prevention:**
  * Use an **80:20 train/test split** with `random_state=42` (stratifying classification when feasible; non-stratified initial split for continuous regression targets).
  * Fit all data-dependent steps—imputation, encoding, scaling, PCA, feature engineering/transformations, and cross-validation hyperparameter tuning—strictly on the training partition or inside CV folds.
  * Never use the test set for model selection, threshold fitting, or tuning, and evaluate models on the same test partition for fair comparison.
* **Duplicates, Identifiers, Missing/Invalid Values & Outliers:**
  * Check for duplicates and identifier columns before splitting; remove confirmed duplicate records and non-predictive IDs and document every decision.
  * Handle missing values, invalid values, and zero denominators safely with explicit justification.
  * Retain genuine domain or risk outliers when they represent real-world signal rather than corrupted entries.
* **Dataset Policy:** Do not upload restricted dataset files to GitHub; document dataset links and retrieval instructions instead.

---

## Pacing & Question Overview

| Task | Marks | Pacing | Dataset | Core Requirements |
| :--- | :---: | :---: | :--- | :--- |
| **Q1. Easy** (`easy.ipynb`) | 20 | 45 min | DS07 — Breast Cancer Wisconsin (Diagnostic) | Fit scaled KNN (`k=5`) for diagnosis using all mean features; report accuracy and malignant-class F1. |
| **Q2. Moderate** (`moderate.ipynb`) | 35 | 75 min | DS01 — Medical Cost Personal | Fit a CART regression tree for charges; compare depths 2, 4, and 6 and OLS; add the `BMI × smoker` feature and report the effect. |
| **Q3. Hard** (`hard.ipynb`) | 45 | 100 min | DS04 — Housing Prices | Compare KNN regression and CART regression for price using all predictors plus `area per bedroom`; tune `k` and depth by 3-fold CV and report holdout errors by furnishing status. |
| **Submission** | — | 20 min | — | Submit executed notebooks, `README.md`, and `requirements.txt` inside folder `26201329/`. |

---

## Detailed Breakdown by Question

### 1. Q1 — Breast Cancer Wisconsin Diagnostic (`easy.ipynb` | 20 Marks)

* **Dataset (`DS07`):** Breast Cancer Wisconsin (Diagnostic) dataset (`data.csv`, 569 rows, 33 columns), containing `id`, `diagnosis` (`M` = Malignant, `B` = Benign), cell-nucleus measurements, and a trailing `Unnamed: 32` column.
* **Data Cleaning & Feature Choices:**
  * Drop `Unnamed: 32` (an empty `NaN` column created by a trailing CSV comma) and inspect/drop `id` after checking uniqueness and duplicate rows so an identifier cannot leak or act as a spurious feature.
  * Check for missing or negative values; retain legitimate zero values in `concavity_mean` and `concave points_mean` (which occur for smooth, non-concave benign nuclei) and keep extreme size/concavity observations that carry genuine diagnostic signal.
  * Select all 10 `*_mean` features (`radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, `compactness_mean`, `concavity_mean`, `concave points_mean`, `symmetry_mean`, `fractal_dimension_mean`) and map `diagnosis` (`M -> 1`, `B -> 0`) so malignant-class F1 is computed for the positive class.
* **Model Choice & Rationale:**
  * Use a `Pipeline` with `StandardScaler` fit strictly on `X_train` followed by `KNeighborsClassifier(n_neighbors=5)` on a stratified 80:20 split (`random_state=42`).
  * Because KNN relies on Euclidean distance, standardizing feature scales prevents large-magnitude features (such as `area_mean`) from dominating smaller-scale features (such as `smoothness_mean`).
* **Evaluation & Interpretation:** Report test accuracy, malignant-class F1, precision, recall, classification report, and confusion matrix, plus a concise interpretation of errors and feature scaling.

---

### 2. Q2 — Medical Cost Personal (`moderate.ipynb` | 35 Marks)

* **Dataset (`DS01`):** Medical Cost Personal dataset (`insurance.csv`, 1,338 initial rows), modeling `charges` from `age`, `sex`, `bmi`, `children`, `smoker`, and `region`.
* **Data Cleaning, Outliers & Feature Engineering:**
  * Check dtypes, missing values, non-positive/invalid values, and exact duplicates; drop exact duplicate rows with explicit justification.
  * Retain high-charge and higher-BMI rows rather than dropping them as outliers, since medical insurance charges are right-skewed and high values represent genuine high-cost cases (especially among smokers).
  * Engineer `bmi_x_smoker` (product of `bmi` and binary smoker indicator) and compare models both on the **Baseline** features and with **`+ BMI × smoker`** on the **exact same 80:20 train/test split** (`random_state=42`).
* **Model Choices & Rationale:**
  * Compare **OLS Linear Regression** (`LinearRegression`) against **CART Regression Trees** (`DecisionTreeRegressor` with `max_depth` in `{2, 4, 6}`).
  * OLS provides a linear additive baseline that illustrates the effect of adding an explicit `BMI × smoker` interaction term, while CART models non-linear thresholds and shows bias–variance trade-offs across depths 2, 4, and 6.
* **Results & Effect of `BMI × smoker`:**

| Feature Set | Model | Train RMSE | Test RMSE | Test MAE | Test R2 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline | CART (depth=2) | 5057.2005 | 4939.8812 | 3312.8449 | 0.8672 |
| Baseline | CART (depth=4) | 4451.9065 | 4345.8752 | 2621.3124 | 0.8972 |
| Baseline | CART (depth=6) | 3965.2813 | 4883.7209 | 2813.9784 | 0.8702 |
| Baseline | OLS Linear Regression | 6081.1069 | 5956.3429 | 4177.0456 | 0.8069 |
| + BMI × smoker | CART (depth=2) | 5790.9528 | 5652.0673 | 4199.8602 | 0.8262 |
| + BMI × smoker | CART (depth=4) | 4509.0208 | 4477.0263 | 2729.2461 | 0.8909 |
| + BMI × smoker | CART (depth=6) | 4157.2700 | 4503.2393 | 2659.4168 | 0.8896 |
| + BMI × smoker | OLS Linear Regression | 4898.7002 | 4572.8112 | 2828.9737 | 0.8862 |

  * In the baseline run, **CART (`depth=4`)** performs best (**Test RMSE = 4345.88**, **Test MAE = 2621.31**, **Test R2 = 0.8972**), outperforming **OLS** (**Test RMSE = 5956.34**, **Test R2 = 0.8069**), while `depth=2` underfits and `depth=6` overfits relative to `depth=4`.
  * Adding `BMI × smoker` sharply improves **OLS** (**Test RMSE drops by 1383.53 to 4572.81**, **Test MAE drops by 1348.07 to 2828.97**, and **Test R2 rises from 0.8069 to 0.8862**) because medical costs jump steeply when high BMI and smoking co-occur.
  * CART already models hierarchical splits across predictors, so adding `bmi_x_smoker` slightly raises error at `depth=2` and `depth=4` while improving `depth=6` (**Test RMSE improves from 4883.72 to 4503.24**, **Test R2 from 0.8702 to 0.8896**).

---

### 3. Q3 — Housing Prices (`hard.ipynb` | 45 Marks)

* **Dataset (`DS04`):** Housing Prices dataset (`Housing.csv`), predicting `price` from numerical features (`area`, `bedrooms`, `bathrooms`, `stories`, `parking`) and categorical features (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`, `furnishingstatus`).
* **Data Cleaning, Feature Engineering & CV Choices:**
  * Audit duplicates, missing/invalid values, and outliers; retain genuine upper-tail home prices/sizes rather than dropping valid market extremes.
  * Safely engineer `area_per_bedroom` (`area / bedrooms` with checks guarding against `bedrooms <= 0` or `NaN`), and place imputation (`SimpleImputer`), scaling (`StandardScaler` for KNN), and one-hot encoding (`OneHotEncoder`) inside leak-free pipelines.
  * Tune **KNN regression** (`n_neighbors`, `weights`) and **CART regression** (`max_depth`, `min_samples_leaf`) via **3-fold cross-validation** (`KFold(n_splits=3, shuffle=True, random_state=42)`) on the 80:20 training split (`random_state=42`). Use `n_jobs=1` in `GridSearchCV` if needed to avoid worker-process termination issues in local/Windows Jupyter environments.
* **Model Choices & Rationale:**
  * Comparing **KNN regression** and **CART regression** contrasts distance-based local averaging over standardized continuous/ratio features against recursive axis-aligned tree splits on housing prices.
  * Breaking down holdout errors by `furnishingstatus` (`furnished`, `semi-furnished`, `unfurnished`) shows how prediction accuracy varies across furnishing segments.
* **Holdout Results by `furnishingstatus`:**

| furnishingstatus | n_test | KNN RMSE | KNN MAE | CART RMSE | CART MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| furnished | 29 | 1738466.22 | 1143957.54 | 2196742.80 | 1598676.47 |
| semi-furnished | 39 | 1581362.61 | 1074504.08 | 1607588.53 | 1187993.27 |
| unfurnished | 41 | 1251913.79 | 984909.92 | 1390921.71 | 1097851.31 |

  * The 3-fold CV-tuned **KNN regressor** achieves lower RMSE and MAE than the tuned **CART regressor** across every `furnishingstatus` category on the held-out test set.
  * Errors are highest for `furnished` homes (wider price dispersion and furnishing/upgrade variability) and lowest for `unfurnished` homes (larger subgroup count here and more consistent baseline pricing).

---

## Dataset Sources & Retrieval Instructions

Raw/restricted datasets are not uploaded to this repository. Download them from Kaggle after accepting dataset terms and place them in your local working or `./data` directory:

* **Q1 (DS07 — Breast Cancer Wisconsin Diagnostic):** `https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data`
  ```bash
  kaggle datasets download -d uciml/breast-cancer-wisconsin-data -p ./data --unzip
  ```
* **Q2 (DS01 — Medical Cost Personal):** `https://www.kaggle.com/datasets/mirichoi0218/insurance`
  ```bash
  kaggle datasets download -d mirichoi0218/insurance -p ./data --unzip
  ```
* **Q3 (DS04 — Housing Prices):** Retrieve the assigned Housing Prices dataset from Kaggle and place the CSV locally (updating the file path in `hard.ipynb` if placed in a subdirectory).

---

## Setup & Execution Instructions

1. Install dependencies from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch Jupyter and execute `easy.ipynb`, `moderate.ipynb`, and `hard.ipynb` with all outputs, charts, and metrics saved:
   ```bash
   jupyter lab
   ```

---

## `requirements.txt`

```text
numpy>=1.26.0
pandas>=2.1.0
matplotlib>=3.8.0
seaborn>=0.13.0
scikit-learn>=1.4.0
jupyter>=1.0.0
ipykernel>=6.29.0
```
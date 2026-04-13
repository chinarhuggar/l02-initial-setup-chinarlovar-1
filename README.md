## Overview

The goal of this lab is to revisit data splitting. This includes advanced techniques in data spending and transformations/balancing of the outcome variable.

# L02 Initial Setup


---

## Repository Structure

```
.
├── data/
│   ├── diabetes.rda
│   ├── diabetes_codebook.txt
│   ├── credit_fraud.rda
│   ├── credit_fraud_codebook.txt
│   ├── rideshare.rda
│   └── rideshare_codebook.txt
├── exercise_1/
│   ├── 1_initial_setup_ex1.R
│   ├── diabetes_train.rda
│   ├── diabetes_test.rda
│   ├── diabetes_folds.rda
│   └── recipe_up.rda
├── exercise_2/
│   ├── 1_initial_setup_ex2.R
│   ├── fraud_train.rda
│   ├── fraud_test.rda
│   ├── fraud_folds.rda
│   └── recipe_down.rda
├── exercise_3/
│   ├── 1_initial_setup_ex3.R
│   ├── rideshare_train.rda
│   ├── rideshare_test.rda
│   ├── rideshare_folds.rda
│   └── recipe_YJ.rda
├── Ahmad_Zalal_L02.qmd
├── Ahmad_Zalal_L02.html
└── README.md
```

---

## R Scripts

| Script | Description |
|--------|-------------|
| `exercise_1/1_initial_setup_ex1.R` | Loads and inspects the diabetes dataset, retypes the outcome as a factor, performs a 70/30 stratified train-test split (seed = 3013), creates an upsampling recipe using `step_upsample()` at a 1:1 ratio, sets up 5-fold repeated cross-validation (3 repeats), and saves all outputs to `exercise_1/`. |
| `exercise_2/1_initial_setup_ex2.R` | Loads and inspects the credit fraud dataset, retypes the outcome as a factor, manually downsamples the full dataset to a 10:1 majority-to-minority ratio (seed = 3013), performs an 80/20 stratified train-test split, creates a downsampling recipe using `step_downsample()` at a 4:1 ratio, sets up 5-fold repeated cross-validation (3 repeats), and saves all outputs to `exercise_2/`. |
| `exercise_3/1_initial_setup_ex3.R` | Loads and inspects the rideshare dataset, drops non-predictive columns (`id`, `datetime`), retypes character columns as factors, removes missingness in `price`, downsamples to 40,000 observations (seed = 1234), performs an 80/20 stratified train-test split (seed = 3013), sets up 5-fold repeated cross-validation (3 repeats), creates a recipe applying a Yeo-Johnson transformation to `price` with `skip = TRUE` alongside standard preprocessing steps, fits a linear regression via resampling, extracts per-fold lambda values to compute RMSE on the original dollar scale, fits a final model on the full training set, and saves all outputs to `exercise_3/`. |

---

## Data

### Exercise 1: Diabetes Dataset
**Source:** [Kaggle — Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)  
**Codebook:** `data/diabetes_codebook.txt`  
**Description:** 768 observations with diagnostic measurements used to predict whether a patient has diabetes (`Diabetes`). Binary outcome; majority-to-minority class ratio of approximately 1.87:1.

### Exercise 2: Credit Card Fraud Dataset
**Source:** [Kaggle — Credit Card Fraud](https://www.kaggle.com/datasets/joebeachcapital/credit-card-fraud/data)  
**Codebook:** `data/credit_fraud_codebook.txt`  
**Description:** 284,807 credit card transactions used to predict whether a transaction was fraudulent (`class`). Severely imbalanced binary outcome; majority-to-minority class ratio of approximately 578:1. Downsampled to 5,412 observations (10:1 ratio) for computational feasibility.

### Exercise 3: Rideshare Dataset
**Source:** [Kaggle — Uber & Lyft Dataset Boston, MA](https://www.kaggle.com/datasets/brllrb/uber-and-lyft-dataset-boston-ma)  
**Codebook:** `data/rideshare_codebook.txt`  
**Description:** 693,071 Uber and Lyft rideshare records used to predict ride `price`. Continuous outcome; right-skewed and multimodal. Downsampled to 40,000 observations for computational feasibility.

---

## Saved Outputs

| File | Description |
|------|-------------|
| `exercise_1/diabetes_train.rda` | Training set — 537 observations |
| `exercise_1/diabetes_test.rda` | Test set — 231 observations |
| `exercise_1/diabetes_folds.rda` | 5-fold CV, 3 repeats (15 folds total), stratified on `Diabetes` |
| `exercise_1/recipe_up.rda` | Upsampling recipe; balances minority class to 1:1 ratio during training |
| `exercise_2/fraud_train.rda` | Training set — 4,329 observations |
| `exercise_2/fraud_test.rda` | Test set — 1,083 observations |
| `exercise_2/fraud_folds.rda` | 5-fold CV, 3 repeats (15 folds total), stratified on `class` |
| `exercise_2/recipe_down.rda` | Downsampling recipe; reduces training data to 4:1 majority-to-minority ratio |
| `exercise_3/rideshare_train.rda` | Training set — 31,999 observations |
| `exercise_3/rideshare_test.rda` | Test set — 8,001 observations |
| `exercise_3/rideshare_folds.rda` | 5-fold CV, 3 repeats (15 folds total), stratified on `price` |
| `exercise_3/recipe_YJ.rda` | Recipe with Yeo-Johnson transformation on `price` (skip = TRUE) and standard predictor preprocessing |

---


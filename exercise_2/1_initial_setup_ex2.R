# L02 Initial Setup ----
# Exercise 2 ----
# Initial data checks & data splitting

# load packages ----
library(tidyverse)
library(tidymodels)
library(themis)
library(here)

# handle common conflicts
tidymodels_prefer()

# task 1: Load & inspect data ----

load(here("data", "credit_fraud.rda"))

glimpse(credit)

# retype outcome as factor
credit <- credit |>
  mutate(class = as.factor(class))

# remove missingness in outcome only
credit <- credit |>
  filter(!is.na(class))

# inspect distribution of outcome
ggplot(credit, aes(class)) +
  geom_bar() +
  labs(
    title = "Distribution of Fraud Class",
    x = "Class (0 = Legitimate, 1 = Fraud)",
    y = "Count"
  )

credit |> count(class)

# majority:minority ratio
fraud_counts <- credit |> count(class)

majority <- max(fraud_counts$n)
minority <- min(fraud_counts$n)

majority / minority

# task 2: Downsample full dataset to 10:1 ratio ----
# keep all minority rows; downsample majority to 10x the minority count

minority_label <- fraud_counts |> slice_min(n, n = 1) |> pull(class)
majority_label <- fraud_counts |> slice_max(n, n = 1) |> pull(class)
n_minority     <- fraud_counts |> slice_min(n, n = 1) |> pull(n)

set.seed(3013)

credit_small <- bind_rows(
  credit |> filter(class == minority_label),
  credit |> filter(class == majority_label) |> slice_sample(n = n_minority * 10)
)

credit_small |> count(class)
nrow(credit_small)

# Task 3: Initial split (80/20) ----

set.seed(3013)

fraud_split <- initial_split(credit_small, prop = 0.8, strata = class)

fraud_train <- training(fraud_split)
fraud_test  <- testing(fraud_split)

nrow(fraud_train)
nrow(fraud_test)

# task 4: Downsample recipe to 4:1 ratio ----
# under_ratio = 4 keeps majority at 4x the minority size

recipe_down <- recipe(class ~ ., data = fraud_train) |>
  step_downsample(
    class,
    under_ratio = 4,
    seed = 3013,
    skip = TRUE
  )

# prep and bake to verify desired ratio
tmp <- recipe_down |>
  prep() |>
  bake(new_data = NULL)

tmp |> count(class)

# task 5: V-fold cross-validation ----
# fold on the original (10:1) training data
# the recipe will apply downsampling internally during resampling

fraud_folds <- vfold_cv(
  fraud_train,
  v = 5,
  repeats = 3,
  strata = class
)

# save
save(fraud_train,   file = here("exercise_2", "fraud_train.rda"))
save(fraud_test,    file = here("exercise_2", "fraud_test.rda"))
save(fraud_folds,   file = here("exercise_2", "fraud_folds.rda"))
save(recipe_down,   file = here("exercise_2", "recipe_down.rda")) 


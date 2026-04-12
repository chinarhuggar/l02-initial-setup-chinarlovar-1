# L02 Initial Setup ----
# Exercise 1 ----
# Initial data checks & data splitting

# load packages ----
library(tidyverse)
library(tidymodels)
library(themis)
library(here)

# handle common conflicts
tidymodels_prefer()

# task 1: Load & inspect data ----

load(here("data", "diabetes.rda"))

glimpse(diabetes)

# retype outcome as factor
diabetes <- diabetes |>
  mutate(Diabetes = as.factor(Diabetes))

# remove missingness in outcome only
diabetes <- diabetes |>
  filter(!is.na(Diabetes))

# inspect distribution of outcome
ggplot(diabetes, aes(Diabetes)) +
  geom_bar() +
  labs(
    title = "Distribution of Diabetes Outcome",
    x = "Diabetes (0 = No, 1 = Yes)",
    y = "Count"
  )

diabetes |> count(Diabetes)

# majority:minority ratio
diabetes_counts <- diabetes |> count(Diabetes)

majority <- max(diabetes_counts$n)
minority <- min(diabetes_counts$n)

majority / minority

# task 3: Initial split (70/30) ----

set.seed(3013)

diabetes_split <- initial_split(diabetes, prop = 0.7, strata = Diabetes)

diabetes_train <- training(diabetes_split)
diabetes_test  <- testing(diabetes_split)

nrow(diabetes_train)
nrow(diabetes_test)

# task 4: Upsample recipe ----
# over_ratio = 1 upsamples minority class to match majority (1:1 balance)

recipe_up <- recipe(Diabetes ~ ., data = diabetes_train) |>
  step_upsample(
    Diabetes,
    over_ratio = 1,
    seed = 3013,
    skip = TRUE
  )

# prep and bake to verify class balance
tmp <- recipe_up |>
  prep() |>
  bake(new_data = NULL)

tmp |> count(Diabetes)

# task 5: V-fold cross-validation ----
# fold on the original (unbalanced) training data
# the recipe will handle upsampling internally during resampling

diabetes_folds <- vfold_cv(
  diabetes_train,
  v = 5,
  repeats = 3,
  strata = Diabetes
)

# save 
save(diabetes_train, file = here("exercise_1", "diabetes_train.rda"))
save(diabetes_test,  file = here("exercise_1", "diabetes_test.rda"))
save(diabetes_folds, file = here("exercise_1", "diabetes_folds.rda"))
save(recipe_up,      file = here("exercise_1", "recipe_up.rda")) 



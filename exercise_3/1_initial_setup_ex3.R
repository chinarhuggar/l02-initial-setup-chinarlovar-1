# L02 Initial Setup ----
# Exercise 3 ----
# Initial data checks & data splitting

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()

# task 1: Load & inspect data ----

load(here("data", "rideshare.rda"))

glimpse(rideshare)

# drop id and datetime (not useful predictors)
# retype character columns as factors
rideshare <- rideshare |>
  select(-id, -datetime) |>
  mutate(across(where(is.character), as.factor))

# remove missingness in outcome only
rideshare <- rideshare |>
  filter(!is.na(price))

# inspect distribution of price -- do not transform yet!
ggplot(rideshare, aes(price)) +
  geom_density() +
  labs(
    title = "Distribution of Rideshare Price (Untransformed)",
    x = "Price ($)",
    y = "Density"
  )

summary(rideshare$price)

# task 2: Downsample to 40k observations ----

set.seed(1234)

rideshare_small <- rideshare |>
  slice_sample(n = 40000)

nrow(rideshare_small)

# task 3: Initial split (80/20) ----
# split before transformation to prevent data leakage
# (lambda must be estimated on training data only)

set.seed(3013)

rideshare_split <- initial_split(rideshare_small, prop = 0.8, strata = price)

rideshare_train <- training(rideshare_split)
rideshare_test  <- testing(rideshare_split)

nrow(rideshare_train)
nrow(rideshare_test)

# task 4: V-fold cross-validation ----

rideshare_folds <- vfold_cv(
  rideshare_train,
  v = 5,
  repeats = 3,
  strata = price
)

# task 5: Recipe with Yeo-Johnson transformation ----
# skip = TRUE is necessary because step_YeoJohnson() transforms the outcome;
# when predicting on new data, we do not want to transform price automatically --
# instead we inverse-transform the predictions manually using the training lambda.
# this mirrors the behavior of step_upsample/downsample with skip = TRUE.

recipe_YJ <- recipe(price ~ ., data = rideshare_train) |>
  step_YeoJohnson(price, skip = TRUE) |>
  step_novel(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors()) |>
  step_nzv(all_numeric_predictors()) |>
  step_corr(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors())

# task 6: Fit linear regression with resampling ----

lm_spec <- linear_reg() |>
  set_engine("lm")

lm_wflow <- workflow() |>
  add_model(lm_spec) |>
  add_recipe(recipe_YJ)

cv_results <- fit_resamples(
  lm_wflow,
  resamples = rideshare_folds,
  control   = control_resamples(save_pred = TRUE, extract = extract_recipe)
)

# RMSE from collect_metrics() is on the Yeo-Johnson scale, NOT the original
# price ($) scale -- it is not directly interpretable as a dollar error.
# we must inverse-transform predictions to get a meaningful RMSE.
collect_metrics(cv_results)

# task 7: Per-fold lambda and RMSE on original scale ----

# extract YJ lambda estimated per fold (step 1 in the recipe)
fold_lambda <- cv_results |>
  select(id, id2, .extracts) |>
  unnest(.extracts) |>
  mutate(
    lambda = map_dbl(.extracts, \(x) tidy(x, number = 1) |> pull(value))
  ) |>
  select(id, id2, lambda)

fold_lambda

# inverse-transform predictions back to original price scale
preds <- collect_predictions(cv_results) |>
  left_join(fold_lambda, by = c("id", "id2")) |>
  mutate(
    pred_original = VGAM::yeo.johnson(.pred,  lambda = lambda, inverse = TRUE),
    price_YJ      = VGAM::yeo.johnson(price, lambda = lambda)
  )

# per-fold RMSE on both scales
cv_rmse <- preds |>
  group_by(id, id2) |>
  summarize(
    rmse_original = rmse_vec(truth = price,    estimate = pred_original),
    rmse_YJ       = rmse_vec(truth = price_YJ, estimate = .pred),
    .groups = "drop"
  )

cv_rmse

mean(cv_rmse$rmse_original)  # mean CV RMSE on original price scale ($)
mean(cv_rmse$rmse_YJ)        # mean CV RMSE on YJ scale

# task 8: Final model on full training data ----

final_fit <- lm_wflow |>
  fit(data = rideshare_train)

# extract lambda from the fitted recipe
fitted_lambda <- final_fit |>
  extract_recipe() |>
  tidy(number = 1) |>
  pull(value)

fitted_lambda

# predict on test set and inverse-transform back to original scale
test_preds <- predict(final_fit, new_data = rideshare_test) |>
  bind_cols(rideshare_test |> select(price)) |>
  mutate(
    price_transformed = VGAM::yeo.johnson(price, lambda = fitted_lambda),
    pred_original     = VGAM::yeo.johnson(.pred, lambda = fitted_lambda, inverse = TRUE)
  )

# RMSE on YJ-transformed scale
rmse_vec(
  truth    = test_preds$price_transformed,
  estimate = test_preds$.pred
)

# RMSE on original price scale ($)
rmse_vec(
  truth    = test_preds$price,
  estimate = test_preds$pred_original
)

# visualization: observed vs predicted on both scales ----

# YJ scale
ggplot(test_preds, aes(x = price_transformed, y = .pred)) +
  geom_point(alpha = 0.2) +
  geom_abline(color = "red", linetype = "dashed") +
  labs(
    title = "Observed vs. Predicted — Yeo-Johnson Scale",
    x     = "Observed Price (YJ-transformed)",
    y     = "Predicted Price (YJ-transformed)"
  )

# original scale
ggplot(test_preds, aes(x = price, y = pred_original)) +
  geom_point(alpha = 0.2) +
  geom_abline(color = "red", linetype = "dashed") +
  labs(
    title = "Observed vs. Predicted — Original Scale",
    x     = "Observed Price ($)",
    y     = "Predicted Price ($)"
  )

# save 
save(rideshare_train, file = here("exercise_3", "rideshare_train.rda"))
save(rideshare_test,  file = here("exercise_3", "rideshare_test.rda"))
save(rideshare_folds, file = here("exercise_3", "rideshare_folds.rda"))
save(recipe_YJ,       file = here("exercise_3", "recipe_YJ.rda"))



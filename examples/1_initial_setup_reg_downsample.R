# Regression: Downsample large data
# And learn to transform the outcome variable

################################################################################
# Suppose we are interested in predicting the
# average daily rate of a hotel stay

# load packages
library(tidyverse)
library(tidymodels)
library(themis)

# Load dataset
hotels <- readr::read_csv('https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv')

################################################################################
# check the distribution 
# adr = average daily rate
ggplot(hotels, aes(adr)) +
  geom_density()

range(hotels$adr) 
# adr has negative values, which doesn't make sense 
# can't use log and box-cox b/c they only work for positive value var 
# let's use step_YeoJohnson() to make adr "look" normal-ish

################################################################################
# let's downsample to 25k
# step_downsample() & step_upsample() only work for classification problem!

set.seed(3013)
25000/ nrow(hotels) # train/split ratio of ~21%

hotels_ds <- initial_split(hotels, prop = 0.21, strata = adr)

# keep train as hotels_small 
# keep test as standalone EDA datasets 
hotels_small <- training(hotels_ds) 
hotels_eda <- testing(hotels_ds)

######### 
# the actual train/test split
hotels_split <- initial_split(hotels_small, prop = 0.8, strata = adr) 
hotels_train <- training(hotels_split) 
hotels_test <- testing(hotels_split)

save(hotels_train, file = "data/example3_train.rda")
save(hotels_test, file = "data/example3_test.rda")
save(hotels_eda, file = "data/example3_eda.rda")

hotels_fold <- vfold_cv(hotels_train, v = 2, repeats = 2, strata = adr) 
save(hotels_fold, file = "data/hotels_folds.rda")

################################## 

# Define a recipe to apply to step_YeoJohnson() 
recipe_YJ <- recipe(adr ~ ., hotels_train) |>
  step_YeoJohnson(adr, skip = TRUE) |> # just like step_upsample(), we want to skip this step at testing 
  step_novel(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_numeric_predictors()) |> 
  step_corr(all_numeric_predictors()) |> 
  step_normalize(all_numeric_predictors()) 

tmp <- recipe_YJ |> 
  prep() |> 
  tidy(number = 1) |> 
  pull(value)

tmp # YJ lambda estimated using all training data 
 
hotels_train_YJ <- hotels_train |> 
  mutate(
    adr_YJ = VGAM::yeo.johnson(adr, lambda = tmp)
  ) 

hotels_test_YJ <- hotels_test |> 
  mutate(
    adr_YJ = VGAM::yeo.johnson(adr, lambda = tmp)
  ) 

ggplot(hotels_train_YJ) + 
  geom_density(aes(x = adr_YJ))

############################### 

# Define a a model and a workflow: 

lm_spec <- linear_reg() |> 
  set_engine("lm") 

lm_wflow <- workflow() |> 
  add_model(lm_spec) |> 
  add_recipe(recipe_YJ) 

################### 
#fit workflow on resamples 

cv_results <- fit_resamples(
  lm_wflow, 
  resamples = hotels_fold, 
  control = control_resamples(save_pred = TRUE, extract = extract_recipe)
)

# collect_metrics(cv_results) 

# Extract the per-repeat and per-fold lambda 
# step_YeoJohnson() is step 1 in recipe_YJ, so number = 1
fold_lambda <- cv_results |> 
  select(id, id2, .extracts) |> # id, id2 = repeat, fold 
  unnest(.extracts) |> 
  mutate(
    lambda = map_dbl(.extracts, \(x) tidy(x, number = 1) |> pull(value))
  ) |> 
  select(id, id2, lambda) 

fold_lambda 

# invert YJs scale predictions back to original scale 
# apply YJ transformation to y_test 

preds <- collect_predictions(cv_results) |> 
  left_join(fold_lambda, by = c("id", "id2")) |> 
  mutate(
    # inverts YJ scale predictions to og scale
    pred_og = VGAM::yeo.johnson(.pred, lambda = lambda, inverse = TRUE), 
    adr_YJ = VGAM::yeo.johnson(adr, lambda = lambda)
  ) 

preds 

# calculate RMSE on both og and YJ scales

cv_rmse <- preds |> 
  group_by(id, id2) |> 
  summarize(
    rmse_og = rmse_vec(truth = adr, estimate = pred_og), 
    rmse_YJ = rmse_vec(truth = adr_YJ, estimate = .pred), 
    .groups = "drop"
  ) 

cv_rmse 
mean(cv_rmse$rmse_og) 
mean(cv_rmse$rmse_YJ) 

collect_metrics(cv_results)
  


# fold the data

# save out training_transformed, testing, folds, and lambda

#################################################################################
# We do our modeling blah blah blah
# now we need to transform our prediction back to the original scale


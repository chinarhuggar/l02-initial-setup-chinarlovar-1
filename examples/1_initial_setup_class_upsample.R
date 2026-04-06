## Classification - upsample to balance classes

# Check the class ratio; 
# Under 10:1 it *might* not be essential.
################################################################################
# Suppose we are interested in predicting whether 
# an individual died when climbing Mt. Everest.

# Load packages
library(tidyverse)
library(tidymodels)
library(themis)

# Load dataset
members <- readr::read_csv('https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-09-22/members.csv') |> 
  filter(peak_name == "Everest") |> 
  mutate(across(where(is.logical), as.factor))

##########################################################
# check the distribution
ggplot(members, aes(died)) +
  geom_bar()

members |>
  count(died)

# What is the ratio?
# majority:minority 
21507 / 306 # 70:1

##########################################################
# What is upsampling?
# downsampling won't inflate the minority class, so you should 
# avoid it when the minority class size is very small

# Upsampling is randomly duplicating the minority class to inflate it 
# to a desired ratio 
# 10:1 upsampling 
# Retain the entire 21,507 majority 
# upsample minority to 1/10 of it = 2,151 

# minority class is 7 times its old size after upsampling
# creating a lot of duplicate information! 

2151 / 306

##########################################################
# Upsample the *training* data

# Step 1: train/test split 

set.seed(3013)   

members_split <- initial_split(members, prop = 0.7, strata = died)  

members_train <- training(members_split)
members_test <- testing(members_split) 

# Step 2: create a recipe a recipe for upsampling 

recipe_up <- recipe(died ~ ., members_train) |> 
  step_upsample(
    died, 
    over_ratio = 0.1, # 10:1 upsampling 
    seed = 3013
    skip = TRUE # this step is skipped for new_data != NULL
  ) |> 
  step_dummy(all_nominal_predictors) #(edit/add step functions to make the recipe work)

# Step 3: prep and bake to verify 

tmp <- recipe_up |> 
  prep() |> 
  bake(new_data = NULL) 

tmp |> count(died)
  
# CV - should I fold on pre on balanced training or original training? 
# Ans - fold on the original training data! 
# Step 4: 

members_fold <- vfold_cv(members_train, v = 5, repeats = 3, strata = died)

# Step 5: specify linear model 

lm_spec <- linear_reg() |> 
  set_engine("glm") |> 

lm_wflow <- workflow() |> 
  add_model(lm_spec) |> 
  add_recipe(recipe_up) 

# Step 6: fit resample
# upsample will be handled internally bt fit_resamples/tunes
results <- fit_resamples(
  lm_wflow, # recipe in Step 2
  resamples = members_fold # data to prep and able recipe on
) 






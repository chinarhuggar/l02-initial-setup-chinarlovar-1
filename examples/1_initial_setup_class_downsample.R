## Classification - downsampling to balance classes

# Check the class ratio; 
# Under 10:1 it *might* not be essential.
################################################################################
# Suppose we are interested in predicting which
# hotel stays include children (vs. do not include children/babies)

# Load packages
library(tidyverse)
library(tidymodels)
library(themis)

# Load dataset
hotels <- readr::read_csv('https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv')

# clean dataset
hotel_stays <- hotels |> 
  filter(is_canceled == 0) |> 
  mutate(
    children = case_when(
      children + babies > 0 ~ "children",
      TRUE ~ "none"
    ),
    required_car_parking_spaces = case_when(
      required_car_parking_spaces > 0 ~ "parking",
      TRUE ~ "none"
    )
  ) |> 
  select(-is_canceled, -reservation_status, -babies)

################################################################################
# check the distribution

ggplot(hotel_stays, aes(children)) +
  geom_bar()

hotel_stays |>
  count(children)

# What is the ratio?

#majority:minority 

69093/6073 # 11.4:1 ratio 

# a balanced dataset is < 10:1 ratio

##########################################################
# What is downsampling?
# Reducing the number of sampels in the majority class to reach 
# the desired ratio with minority class 
# Desired ratio = 2:1 
# n children = 6073 
# n none     = 6073 * 2 = 12,146 
# n total.   = 6073 * 3 = 18,219

##########################################################
# downsample the majority class 
# downsample is a random process
set.seed(1234) 

# Ver 1 

hotel_small_v1 <- hotel_stays |> 
  group_by(children) |>
  slice_sample(n = 6073 * 2) 

hotel_small_v1 |> 
  count(children)

# Ver 2 
# 2:1 downsample 
recipe_down <- recipe(children ~ ., data = hotel_stays) |>
  step_downsample(
    children, 
    under_ratio = 2, 
    seed = 3013
  ) 

hotel_small_v2 <- recipe_down |> 
  prep() |> 
  bake(new_data = NULL) 

hotel_small_v2 |> 
  count(children)
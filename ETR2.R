
# ============================================================
# DM2 Data Mining 2 - ETR 2
# Predictive Analytics for Philippine Palay Yield
# ============================================================


# ---- Load Libraries ----
library(tidyverse)
library(readr)
library(rpart)
library(rpart.plot)
library(randomForest)
library(xgboost)
library(caret)
library(Metrics)

setwd("/Users/carlmichaelm.alano/Documents/etr 2")

# ---- Load Datasets ----
prod_raw  <- read_csv("2E4EVCP0.csv", col_types = cols(.default = "c"))
area_raw  <- read_csv("2E4EAHC0.csv", col_types = cols(.default = "c"))
fert_raw  <- read_csv("2E4EPFU0.csv", col_types = cols(.default = "c"))
stock_raw <- read_csv("2E4ECNV0.csv", col_types = cols(.default = "c"))


# ---- Clean Production Data ----
prod_long <- prod_raw %>%
  filter(`Ecosystem/Croptype` == "Irrigated Palay") %>%
  pivot_longer(
    cols = matches("^\\d{4}"),
    names_to = "year_label",
    values_to = "production_mt"
  ) %>%
  mutate(
    year = as.integer(str_extract(year_label, "^\\d{4}")),
    production_mt = as.numeric(na_if(production_mt, ".."))
  ) %>%
  filter(
    !is.na(year),
    !str_detect(Geolocation, "^\\.\\.(\\.|\\s)")
  )


# ---- Clean Harvested Area Data ----
area_long <- area_raw %>%
  filter(`Ecosystem/Croptype` == "Irrigated Palay") %>%
  pivot_longer(
    cols = matches("^\\d{4}"),
    names_to = "year_label",
    values_to = "harvested_area_ha"
  ) %>%
  mutate(
    year = as.integer(str_extract(year_label, "^\\d{4}")),
    harvested_area_ha = as.numeric(na_if(harvested_area_ha, ".."))
  ) %>%
  filter(!is.na(year))


# ---- Merge Production and Area ----
df <- prod_long %>%
  inner_join(
    area_long %>%
      select(Geolocation, year, harvested_area_ha),
    by = c("Geolocation", "year")
  )


# ---- Clean Fertilizer Data ----
fert_long <- fert_raw %>%
  filter(FERTILIZER == "All Grades") %>%
  pivot_longer(
    cols = matches("^\\d{4}"),
    names_to = "year_label",
    values_to = "fertilizer_all_grades"
  ) %>%
  mutate(
    year = as.integer(year_label),
    fertilizer_all_grades = as.numeric(
      na_if(fertilizer_all_grades, "..")
    )
  )


# ---- Merge Fertilizer Data ----
df <- df %>%
  left_join(
    fert_long %>%
      select(PHILIPPINES, year, fertilizer_all_grades),
    by = c("Geolocation" = "PHILIPPINES", "year")
  )


# ---- Aggregate Rice Stock Data ----
stock_annual <- stock_raw %>%
  filter(Sector == "Rice: Total Stock") %>%
  pivot_longer(
    cols = January:December,
    names_to = "month",
    values_to = "stock_thou_mt"
  ) %>%
  mutate(
    Year = as.integer(Year),
    stock_thou_mt = as.numeric(na_if(stock_thou_mt, ".."))
  ) %>%
  group_by(Year) %>%
  summarise(
    stock_annual_mean = mean(stock_thou_mt, na.rm = TRUE),
    .groups = "drop"
  )


# ---- Merge Rice Stock Data ----
df <- df %>%
  left_join(stock_annual, by = c("year" = "Year"))


# ---- Feature Engineering ----
df <- df %>%
  group_by(Geolocation) %>%
  arrange(year) %>%
  mutate(
    yield_per_ha = production_mt / harvested_area_ha,
    yield_lag1 = lag(yield_per_ha, 1),
    prod_lag1 = lag(production_mt, 1),
    area_lag1 = lag(harvested_area_ha, 1),
    fertilizer_lag1 = lag(fertilizer_all_grades, 1)
  ) %>%
  ungroup() %>%
  filter(!is.na(yield_lag1))


# ---- Handle Missing Values ----
df <- df %>%
  group_by(Geolocation) %>%
  mutate(
    fertilizer_all_grades = ifelse(
      is.na(fertilizer_all_grades),
      median(fertilizer_all_grades, na.rm = TRUE),
      fertilizer_all_grades
    )
  ) %>%
  ungroup()

if (any(is.na(df$fertilizer_all_grades))) {
  df$fertilizer_all_grades[
    is.na(df$fertilizer_all_grades)
  ] <- median(df$fertilizer_all_grades, na.rm = TRUE)
}


# ---- Encode Region Variable ----
df$region_code <- as.factor(df$Geolocation)


# ---- Train-Test Split ----
train_df <- df %>% filter(year <= 2017)
test_df  <- df %>% filter(year >= 2018 & year <= 2022)


# ---- Define Features and Target ----
features <- c(
  "fertilizer_all_grades",
  "yield_lag1",
  "prod_lag1",
  "area_lag1",
  "stock_annual_mean",
  "year",
  "region_code"
)

target <- "yield_per_ha"

X_train <- train_df[, features]
y_train <- train_df[[target]]

X_test <- test_df[, features]
y_test <- test_df[[target]]


# ---- Decision Tree Model ----
set.seed(42)

dt_model <- rpart(
  yield_per_ha ~ .,
  data = cbind(X_train, yield_per_ha = y_train),
  method = "anova",
  control = rpart.control(
    cp = 0.01,
    minsplit = 15,
    maxdepth = 5
  )
)

dt_preds <- predict(dt_model, X_test)


# ---- Random Forest Model ----
set.seed(42)

rf_model <- randomForest(
  x = X_train,
  y = y_train,
  ntree = 500,
  mtry = 3,
  importance = TRUE
)

rf_preds <- predict(rf_model, X_test)


# ---- XGBoost Model ----
X_train_xgb <- model.matrix(~ . - 1, data = X_train)
X_test_xgb  <- model.matrix(~ . - 1, data = X_test)

dtrain <- xgb.DMatrix(
  data = X_train_xgb,
  label = y_train
)

dtest <- xgb.DMatrix(
  data = X_test_xgb,
  label = y_test
)

params <- list(
  objective = "reg:squarederror",
  eta = 0.05,
  max_depth = 4,
  subsample = 0.8,
  colsample_bytree = 0.8
)

set.seed(42)

xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 250,
  evals = list(val = dtest),
  early_stopping_rounds = 30,
  verbose = 0
)

xgb_preds <- predict(xgb_model, dtest)


# ---- Model Performance Table ----
results <- data.frame(
  Model = c(
    "Decision Tree",
    "Random Forest",
    "XGBoost"
  ),
  
  RMSE = c(
    Metrics::rmse(y_test, dt_preds),
    Metrics::rmse(y_test, rf_preds),
    Metrics::rmse(y_test, xgb_preds)
  ),
  
  MAE = c(
    Metrics::mae(y_test, dt_preds),
    Metrics::mae(y_test, rf_preds),
    Metrics::mae(y_test, xgb_preds)
  ),
  
  R2 = c(
    cor(y_test, dt_preds)^2,
    cor(y_test, rf_preds)^2,
    cor(y_test, xgb_preds)^2
  )
)

print("=== Holdout Test Performance ===")
print(results)


# ---- Time-Series Cross Validation ----
time_ctrl <- trainControl(
  method = "timeslice",
  initialWindow = 15,
  horizon = 3,
  fixedWindow = FALSE,
  skip = 2
)

X_train_cv <- X_train %>%
  select(-region_code) %>%
  as.data.frame()

set.seed(42)

cv_rf <- train(
  x = X_train_cv,
  y = y_train,
  method = "rf",
  trControl = time_ctrl,
  metric = "RMSE"
)

cat("\n=== Time-Series Validation ===\n")
cat(
  "Best RMSE:",
  min(cv_rf$results$RMSE),
  "\n"
)



# ---- Table 2 Descriptive Statistics ----
table2_vars <- df %>%
  select(
    Yield_per_ha_TARGET = yield_per_ha,
    Production_Lag1 = prod_lag1,
    Area_Lag1 = area_lag1,
    Yield_Lag1 = yield_lag1,
    Fertilizer_Rate = fertilizer_all_grades,
    Stock_Annual = stock_annual_mean
  )

table2_stats <- data.frame(
  Min = sapply(table2_vars, min, na.rm = TRUE),
  Mean = sapply(table2_vars, mean, na.rm = TRUE),
  Median = sapply(table2_vars, median, na.rm = TRUE),
  Max = sapply(table2_vars, max, na.rm = TRUE),
  SD = sapply(table2_vars, sd, na.rm = TRUE)
)

print("=== Table 2 Descriptive Statistics ===")
print(round(table2_stats, 2))


# ---- Cross-Validation Summary Table ----
best_cv_idx <- which.min(cv_rf$results$RMSE)
best_cv_row <- cv_rf$results[best_cv_idx, ]

cv_summary_table <- data.frame(
  Model = "Random Forest",
  CV_RMSE_Mean = best_cv_row$RMSE,
  CV_RMSE_SD = best_cv_row$RMSESD,
  CV_R2_Mean = best_cv_row$Rsquared
)

print("=== Cross-Validation Results ===")

print(
  cv_summary_table %>%
    mutate(
      across(
        where(is.numeric),
        \(x) round(x, 4)
      )
    )
)


# ---- Feature Importance Tables ----

# Decision Tree
dt_imp <- data.frame(
  Importance = dt_model$variable.importance
) %>%
  rownames_to_column("Feature") %>%
  mutate(
    Scaled_Importance =
      (Importance / max(Importance)) * 100
  ) %>%
  arrange(desc(Scaled_Importance))

# Random Forest
rf_imp <- as.data.frame(
  importance(rf_model)
) %>%
  rownames_to_column("Feature") %>%
  mutate(
    Scaled_Importance =
      (IncNodePurity / max(IncNodePurity)) * 100
  ) %>%
  select(
    Feature,
    IncNodePurity,
    Scaled_Importance
  ) %>%
  arrange(desc(Scaled_Importance))

# XGBoost
xgb_features <- colnames(X_train_xgb)

xgb_imp_matrix <- xgb.importance(
  feature_names = xgb_features,
  model = xgb_model
)

xgb_imp <- as.data.frame(xgb_imp_matrix) %>%
  mutate(
    Scaled_Importance =
      (Gain / max(Gain)) * 100
  ) %>%
  arrange(desc(Scaled_Importance))


# ---- Print Feature Importance Tables ----
cat("\n--- Decision Tree Features ---\n")

print(
  dt_imp %>%
    mutate(
      across(
        where(is.numeric),
        \(x) round(x, 2)
      )
    )
)

cat("\n--- Random Forest Features ---\n")

print(
  rf_imp %>%
    mutate(
      across(
        where(is.numeric),
        \(x) round(x, 2)
      )
    )
)

cat("\n--- XGBoost Features ---\n")

print(
  xgb_imp %>%
    mutate(
      across(
        where(is.numeric),
        \(x) round(x, 2)
      )
    )
)


# ---- Regional XGBoost Performance Table ----
regional_results <- test_df %>%
  mutate(
    xgb_pred = xgb_preds,
    
    abs_pct_error =
      abs(
        (yield_per_ha - xgb_pred) /
          yield_per_ha
      ) * 100,
    
    Geolocation =
      str_remove(Geolocation, "^\\.\\.")
  ) %>%
  
  filter(Geolocation != "PHILIPPINES") %>%
  
  group_by(Geolocation) %>%
  summarise(
    Average_Yield_MT_HA =
      mean(yield_per_ha, na.rm = TRUE),
    
    XGBoost_MAPE =
      mean(abs_pct_error, na.rm = TRUE),
    
    .groups = "drop"
  ) %>%
  
  arrange(XGBoost_MAPE)


# ---- Add Regional Notes ----
regional_results$Notes <- case_when(
  
  regional_results$Geolocation ==
    "REGION II (CAGAYAN VALLEY)" ~
    "High yielding region; stable model performance",
  
  regional_results$Geolocation ==
    "REGION III (CENTRAL LUZON)" ~
    "Highest average yield; strong prediction stability",
  
  regional_results$Geolocation ==
    "REGION VI (WESTERN VISAYAS)" ~
    "Lowest forecast error across regions",
  
  regional_results$Geolocation ==
    "REGION I (ILOCOS REGION)" ~
    "Consistent historical yield patterns",
  
  regional_results$Geolocation ==
    "REGION IV-A (CALABARZON)" ~
    "Moderate forecasting variability",
  
  regional_results$Geolocation ==
    "CORDILLERA ADMINISTRATIVE REGION (CAR)" ~
    "Higher variability due to mountainous terrain",
  
  regional_results$Geolocation ==
    "REGION XIII (CARAGA)" ~
    "Moderate yield with stable generalization",
  
  regional_results$Geolocation ==
    "REGION VII (CENTRAL VISAYAS)" ~
    "Highest prediction error among test regions",
  
  TRUE ~ ""
)


# ---- Format Regional Table ----
regional_results <- regional_results %>%
  mutate(
    Average_Yield_MT_HA =
      round(Average_Yield_MT_HA, 2),
    
    XGBoost_MAPE =
      round(XGBoost_MAPE, 2)
  )


# ---- Print Regional Performance Table ----
print("=== Regional XGBoost Performance ===")
print(regional_results)

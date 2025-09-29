# Housing Price Predictor

This project predicts housing prices using a **Random Forest Regressor** model with **scikit-learn**. The pipeline handles both numerical and categorical features, including preprocessing steps like imputation, scaling, and one-hot encoding.

## Features

- Handles both numerical and categorical data
- Preprocessing pipeline using `ColumnTransformer`
- Stratified train-test split based on income categories
- Random Forest model for regression
- Save/load trained model and pipeline with `joblib`
- Easy inference from CSV input



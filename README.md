# Rainfall Prediction Model

This notebook outlines the process of building a machine learning model to predict rainfall using various atmospheric and environmental features.

## Table of Contents
1. [Introduction](#introduction)
2. [Data Loading and Initial Exploration](#data-loading-and-initial-exploration)
3. [Data Preprocessing](#data-preprocessing)
4. [Handling Class Imbalance](#handling-class-imbalance)
5. [Model Training and Hyperparameter Tuning](#model-training-and-hyperparameter-tuning)
6. [Model Evaluation](#model-evaluation)
7. [Model Persistence](#model-persistence)

## 1. Introduction
This project aims to develop a classification model that can predict whether there will be rainfall ('yes' or 'no') based on meteorological data. The primary goal is to demonstrate a typical machine learning workflow, including data cleaning, feature engineering, handling class imbalance, model training, and evaluation.

## 2. Data Loading and Initial Exploration
The data is loaded from `Rainfall.csv`.
- Initial checks on data shape, head, and info to understand its structure and data types.
- Identified and inspected unique values for categorical/identifier columns like 'day'.
- Checked for missing values using `df.isna().sum()`.

## 3. Data Preprocessing
- **Column Cleaning**: Removed leading/trailing spaces from column names.
- **Feature Dropping**: The 'day' column was dropped as it's an identifier and not directly useful for prediction.
- **Missing Value Imputation**: Missing values in 'winddirection' were filled with the mean, while 'windspeed' missing values were filled with the mode, based on box plot observations.
- **Categorical Encoding**: The 'rainfall' column (target variable) was converted from 'yes'/'no' to 1/0 for numerical processing.
- **Feature Selection**: Highly correlated columns such as 'maxtemp', 'temparature', and 'mintemp' were dropped to reduce multicollinearity and simplify the model, retaining 'dewpoint' as a representative temperature-related feature.

## 4. Handling Class Imbalance
- The target variable 'rainfall' showed class imbalance (more 'yes' than 'no').
- **Downsampling**: The majority class ('yes') was downsampled to match the number of samples in the minority class ('no') to create a balanced dataset for training, using `resample` from `sklearn.utils`.
- The downsampled dataset was then shuffled.

## 5. Model Training and Hyperparameter Tuning
- **Data Splitting**: The processed data was split into training and testing sets (80/20 split) using `train_test_split`.
- **Model Selection**: A `RandomForestClassifier` was chosen for its robustness and performance.
- **Hyperparameter Tuning**: `GridSearchCV` was employed to find the optimal hyperparameters for the RandomForestClassifier.
  - `param_grid` included varying `n_estimators`, `max_features`, `max_depth`, `min_samples_split`, and `min_samples_leaf`.
  - 5-fold cross-validation (`cv=5`) was used during the grid search.

## 6. Model Evaluation
- The best estimator found by `GridSearchCV` was used to make predictions on the test set.
- Model performance was assessed using:
  - **Accuracy Score**: Overall correctness of predictions.
  - **Confusion Matrix**: Visual representation of true/false positives/negatives.
  - **Classification Report**: Detailed metrics including precision, recall, and f1-score for each class.
  - **Cross-validation scores**: evaluated on the training data.

## 7. Model Persistence
- The trained model, along with its feature names, was saved to a pickle file (`model.pkl`) for future use, demonstrating how to save and load a trained model.

# Used Car Price Prediction App

An end-to-end Machine Learning web application built with **Python**, **Google Colab**, **Scikit-learn**, and **Streamlit** to predict the resale price (`selling_price_inr`) of used cars based on vehicle specifications and usage details.

## Project Overview

This application is the final deployment deliverable of the NeoStark Machine Learning internship project, bringing together all stages completed in Google Colab:

- **Dataset Exploration:** Analyzed 100,000 car records across features such as `brand`, `model`, `manufacturing_year`, `kilometers_driven`, `fuel_type`, `transmission`, `owner_type`, `seller_type`, `city`, `mileage_kmpl`, `engine_cc`, `max_power_bhp`, and `seats`, with `selling_price_inr` as the target variable.
- **Data Cleaning & Preprocessing:** Handled missing values, duplicates, inconsistent categories, and unrealistic outliers while preserving the raw dataset separately.
- **Exploratory Data Analysis (EDA):** Examined target distributions, histograms, box plots, scatter plots, categorical counts, and correlation heatmaps.
- **Feature Engineering:** Derived `car_age` from `manufacturing_year`, selected relevant predictors, encoded categorical variables, applied scaling without data leakage, and split data into train/test sets.
- **Model Training & Evaluation:** Trained and compared **Linear Regression**, **Decision Tree Regressor**, and **Random Forest Regressor** using **MAE**, **MSE**, **RMSE**, and **R²**, followed by hyperparameter tuning.
- **Pipeline Serialization:** Exported the final preprocessing and trained regression pipeline as `used_car_price_pipeline.joblib` using Joblib.
- **Web Application & Deployment:** Built an interactive Streamlit interface (`app.py`) with input validation and deployed it via GitHub and Streamlit Community Cloud.

## Repository Structure

```text
used-car-price-predictor/
├── app.py                          # Streamlit web application
├── used_car_price_pipeline.joblib  # Serialized preprocessing + ML model pipeline
├── requirements.txt                # Python dependencies for deployment
└── README.md                       # Project documentation
'''

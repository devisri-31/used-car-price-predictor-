# NeoStark Task 8 — Used Car Price Prediction

End-to-end used car price prediction workflow built on `used_car_cleaned_final.csv` (100,000 rows, 15 columns) using a scikit-learn `Pipeline` (`ColumnTransformer` + `RandomForestRegressor`).

## Model Performance
- **MAE:** ₹72,050.69
- **R²:** 0.9267

## Files
- `Neostark_task_8.ipynb` — Training, evaluation, and pipeline export notebook
- `used_car_price_pipeline.joblib` — Exported scikit-learn pipeline
- `app.py` — Streamlit web app for interactive price prediction
- `requirements.txt` — Pinned runtime dependencies

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- `car_age` is computed dynamically using `datetime.now().year`, so predictions may shift slightly across calendar years.
- Verify the exported `used_car_price_pipeline.joblib` file size and `joblib.load()` check before deploying.

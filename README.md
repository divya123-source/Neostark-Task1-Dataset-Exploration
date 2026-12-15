# NeoStark Machine Learning Internship

This repository contains the used-car price prediction machine learning internship work for Tasks 1–7, covering dataset exploration, data cleaning, exploratory data analysis, feature engineering, model building, evaluation and optimization, and a deployed Streamlit prediction application.

## Task 5 model artifact

`task5_outputs/random_forest_regressor.pkl` is approximately 708 MB, larger than GitHub's 100 MB limit for a regular Git file. The trained Random Forest model is therefore intentionally **kept locally and ignored by Git**. No Git LFS configuration is required for this workflow. The Linear Regression and Decision Tree model files, predictions, metrics, and visualizations remain eligible for ordinary Git tracking.

The Random Forest is reproducible from the Task 5 notebook and Task 4 prepared data (include the notebook and the Task 4 files in the repository):

1. Keep `task4_outputs/` available, including `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `feature_names.csv`, and `preprocessing_pipeline.pkl`.
2. Open `task5_model_building_training.ipynb` in Jupyter with the project environment and run all cells from the beginning.
3. The notebook trains all three baseline models and regenerates the predictions, metrics, visualizations, and serialized models in `task5_outputs/`. This takes several minutes; rerun it only when those outputs need to be regenerated.
4. The regenerated `random_forest_regressor.pkl` stays on the local machine and remains ignored by Git.

The notebook was developed with Python 3.9 and scikit-learn 1.6.1. Use compatible versions of the notebook's Python dependencies when reproducing the saved results. Joblib model files should only be loaded from a trusted source.

If a downloadable Random Forest artifact is needed later, distribute it as a versioned GitHub Release asset or through an approved external model-storage service, then document its version and retrieval steps here. Do not add the 708 MB model to regular Git history.


## Task 6: Model Evaluation and Optimization

Task 6 evaluates the baseline models and performs hyperparameter optimization of the Random Forest Regressor.

### Best Model Performance

The Random Forest Regressor achieved the best test performance:

- MAE: ₹50,997.33
- RMSE: ₹83,434.42
- R²: 0.9538

The optimized Random Forest achieved an RMSE of ₹86,424.64. Hyperparameter optimization did not improve the baseline model's test performance.

### Task 6 Deliverables

- Model evaluation comparison
- Actual vs predicted values
- Hyperparameter optimization results
- Optimized end-to-end pipeline
- Performance and residual visualizations

The optimized pipeline is saved as `task6_outputs/optimized_used_car_pipeline.pkl`.

## Task 7: Used Car Price Prediction web application

Task 7 provides a Streamlit web app that estimates a used car's resale price from the cleaned project dataset. The dataset contains **100,000 rows and 15 columns**: a `car_id`, 13 input specifications, and the `selling_price_inr` target. `car_id` is excluded from prediction. Input bounds and choices are derived from the cleaned dataset, and the model dropdown is filtered to valid brand/model pairs.

### Model and prediction workflow

The app uses the **original Task 5 Random Forest Regressor**, which performed better on the held-out test set than the Task 6 tuned model. The saved Task 4 preprocessing pipeline calculates car age, scales numerical inputs, and one-hot encodes categories. Its 98 transformed features were verified to match the Random Forest's expected feature count and order.

The application collects the 13 raw input values into a DataFrame with the expected column names, validates them, and passes the DataFrame to the complete saved pipeline. The pipeline handles preprocessing internally and returns the predicted `selling_price_inr`, displayed in Indian Rupees. It does not use or retrain the approximately 708 MB source Random Forest file.

Task 5 held-out evaluation for the selected original Random Forest:

- MAE: **₹50,997.33**
- RMSE: **₹83,434.42**
- R²: **0.9538**

These are test-set summary metrics, not a guarantee of accuracy for any individual car.

### Project files

```text
app.py
requirements.txt
runtime.txt
cleaned_used_car_dataset.csv
task4_outputs/
  preprocessing_pipeline.pkl
task5_outputs/
  random_forest_regressor.pkl       # local only; ignored by Git (about 708 MB)
task7_outputs/
  used_car_price_pipeline.pkl       # deployable combined pipeline (about 94 MB)
  build_used_car_pipeline.py        # verifies/rebuilds it when the source model is local
  screenshots/
    01_application_home.png
    02_user_input_form.png
    03_live_prediction.png
```

### Install and run locally

Python 3.11 is selected for Streamlit Community Cloud in `runtime.txt`. The pinned runtime dependencies are listed in `requirements.txt`. From the repository directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. The model pipeline is already included; do not run the builder unless you intentionally need to regenerate it. Regeneration requires the local Task 5 Random Forest file:

```bash
python task7_outputs/build_used_car_pipeline.py
```

The builder checks the raw input schema, feature count/order, manual-versus-combined prediction parity, and reloads the serialized result. It does not retrain the model.

### Streamlit Community Cloud deployment

The app is deployed from this repository's `main` branch with `app.py` as its entry point and `runtime.txt` selecting Python 3.11. The pinned versions in `requirements.txt` match the tested application environment. The committed deployable pipeline is below GitHub's 100 MB per-file limit; the original Task 5 Random Forest remains excluded from Git.

- GitHub repository: [divya123-source/Neostark-Task1-Dataset-Exploration](https://github.com/divya123-source/Neostark-Task1-Dataset-Exploration)
- Live Streamlit application: [divya-used-car-price-prediction.streamlit.app](https://divya-used-car-price-prediction.streamlit.app/)

### Screenshots

The following are real screenshots captured from the live Streamlit application. The prediction screenshot records a successful run and its displayed INR result.

**Application home and introduction**

![Live application home page](task7_outputs/screenshots/01_application_home.png)

**Car specification input form**

![Live application input form](task7_outputs/screenshots/02_user_input_form.png)

**Successful live prediction**

![Live application prediction output](task7_outputs/screenshots/03_live_prediction.png)

# NeoStark Machine Learning Internship

This repository contains the used-car price prediction machine learning internship work for Tasks 1–6, covering dataset exploration, data cleaning, exploratory data analysis, feature engineering, model building, and model evaluation and optimization. The Task 5 baseline training notebook uses the prepared Task 4 train/test matrices and reports model performance on the held-out test data.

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

Task 7 adds a Streamlit application that estimates a used car's resale price from its year, usage, engine details, and categorical specifications. The form offers categorical choices and numeric bounds derived from the committed cleaned dataset; model options are filtered to the selected brand using observed brand/model pairs. `car_id` is not used as a model feature.

The application uses the **original Task 5 Random Forest Regressor** together with the fitted Task 4 preprocessing pipeline. Compatibility was checked against the Task 4 feature names: preprocessing produces 98 features in the same order used to train the Random Forest. A raw one-row input produced the same prediction when passed through the combined pipeline as when preprocessing and prediction were run separately.

### Install and run locally

From the project directory, activate the existing virtual environment and install the pinned runtime dependencies:

```bash
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Model artifact

The app loads `task7_outputs/used_car_price_pipeline.pkl`, a separate deployable copy containing the Task 4 preprocessing and Task 5 Random Forest. It does not load or retrain the 708 MB Task 5 model directly. To regenerate this artifact on a machine that has the original Task 5 model locally, run:

```bash
python task7_outputs/build_used_car_pipeline.py
```

The build script verifies input feature order, the 98-feature output, and prediction equivalence before and after serialization. The Task 5 source pickle remains ignored by Git. If the compressed Task 7 pipeline exceeds GitHub's 100 MiB regular-file limit, do not commit it as an ordinary file; store it in a versioned external model store or GitHub Release and update the app to download it from that trusted source.

### Deploy with Streamlit Community Cloud

1. Push the app, `requirements.txt`, cleaned dataset, and deployable Task 7 pipeline to the repository.
2. In Streamlit Community Cloud, create an app from this repository and select the `main` branch and `app.py` as the entry point.
3. Wait for the build to finish, open the assigned app URL, and test at least one prediction.

Repository: [divya123-source/Neostark-Task1-Dataset-Exploration](https://github.com/divya123-source/Neostark-Task1-Dataset-Exploration)

Public Streamlit app URL: **Not deployed yet.**

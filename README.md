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

# NeoStark Machine Learning Internship

This repository contains the used-car price prediction internship work for Tasks 1–5. The Task 5 baseline training notebook uses the prepared Task 4 train/test matrices and reports model performance on the held-out test data.

## Task 5 model artifact

`task5_outputs/random_forest_regressor.pkl` is approximately 708 MB, larger than GitHub's 100 MB limit for a regular Git file. The trained Random Forest model is therefore intentionally **kept locally and ignored by Git**. No Git LFS configuration is required for this workflow. The Linear Regression and Decision Tree model files, predictions, metrics, and visualizations remain eligible for ordinary Git tracking.

The Random Forest is reproducible from the Task 5 notebook and Task 4 prepared data (include the notebook and the Task 4 files in the repository):

1. Keep `task4_outputs/` available, including `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `feature_names.csv`, and `preprocessing_pipeline.pkl`.
2. Open `task5_model_building_training.ipynb` in Jupyter with the project environment and run all cells from the beginning.
3. The notebook trains all three baseline models and regenerates the predictions, metrics, visualizations, and serialized models in `task5_outputs/`. This takes several minutes; rerun it only when those outputs need to be regenerated.
4. The regenerated `random_forest_regressor.pkl` stays on the local machine and remains ignored by Git.

The notebook was developed with Python 3.9 and scikit-learn 1.6.1. Use compatible versions of the notebook's Python dependencies when reproducing the saved results. Joblib model files should only be loaded from a trusted source.

If a downloadable Random Forest artifact is needed later, distribute it as a versioned GitHub Release asset or through an approved external model-storage service, then document its version and retrieval steps here. Do not add the 708 MB model to regular Git history.

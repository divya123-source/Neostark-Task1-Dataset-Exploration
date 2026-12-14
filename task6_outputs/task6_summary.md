# Task 6: Model Evaluation and Optimization

## Dataset and split

- Source: existing `cleaned_used_car_dataset.csv` (100,000 rows × 15 columns).
- Target: `selling_price_inr`; `car_id` is excluded from all inputs.
- Task 4 split: 80,000 training rows and 20,000 test rows; the recreated target and transformed test features were verified against saved Task 4 artifacts.
- All reported test metrics use the same 20,000 observations.

## Test-set model metrics

| Model | MAE_INR | MSE_INR2 | RMSE_INR | R2 |
| --- | --- | --- | --- | --- |
| Random Forest Regressor | 50997.3315 | 6961301703.3950 | 83434.4156 | 0.9538 |
| Optimized Random Forest Regressor | 53178.1730 | 7469218742.3545 | 86424.6420 | 0.9505 |
| Decision Tree Regressor | 72653.8000 | 14242517200.0000 | 119342.0177 | 0.9055 |
| Linear Regression | 109251.6028 | 28032186984.2175 | 167428.1547 | 0.8141 |

## Residual error patterns

| Model | Mean_residual_INR | Median_residual_INR | 95th_percentile_absolute_error_INR | Underprediction_rate_percent |
| --- | --- | --- | --- | --- |
| Linear Regression | 263.67 | -28959.88 | 285591.10 | 40.20 |
| Decision Tree Regressor | -216.50 | 0.00 | 241000.00 | 49.21 |
| Random Forest Regressor | -1123.55 | -3005.00 | 168268.50 | 46.63 |
| Optimized Random Forest Regressor | 310.69 | -3185.32 | 175055.44 | 46.82 |

Residual = actual − predicted. A positive residual is an underprediction; a negative residual is an overprediction. The 95th-percentile absolute error summarizes the upper tail of test errors.

Best model by test RMSE: **Random Forest Regressor**.

MAE and RMSE are in INR; MSE is in INR²; larger R² is better. Lower MAE/MSE/RMSE is better.

## Optimization

- Selection metric: 3-fold shuffled CV RMSE, using 4 sampled hyperparameter settings.
- Search used raw Task 4 training records only. Task 4 preprocessing was cloned inside the CV pipeline so each fold fitted preprocessing only on its training partition.
- Best cross-validation RMSE: ₹89,846.26.
- Selected parameters: `{"regressor__max_depth": null, "regressor__max_features": 0.7, "regressor__max_samples": 0.7, "regressor__min_samples_leaf": 4, "regressor__min_samples_split": 5, "regressor__n_estimators": 30}`.
- Optimized test RMSE increased by ₹2,990.23 (3.58%) compared with the Task 5 Random Forest; this search did not improve test RMSE.

## Leakage prevention and reusable pipeline

- The held-out test set was not used for tuning or fitting.
- The final end-to-end pipeline was refit on raw Task 4 training records and contains preprocessing plus the optimized Random Forest.
- The serialized pipeline was reloaded and given a raw input DataFrame (13 original feature columns, no ID or target); it returned a finite numeric INR prediction.
- The unseen-category smoke test passed, and reloaded predictions matched predictions before serialization.

## Deliverables

- `model_evaluation_comparison.csv`
- `actual_vs_predicted_task6.csv`
- `optimization_results.csv`
- `optimized_used_car_pipeline.pkl`
- `visualizations/model_performance_comparison.png`
- `visualizations/actual_vs_predicted.png`
- `visualizations/residual_distribution.png`
- `visualizations/optimization_comparison.png`

## Interpretation

Residuals are actual price minus predicted price. Positive residuals indicate underprediction; negative residuals indicate overprediction. Review the saved residual distribution and prediction table for the error spread and individual cases.

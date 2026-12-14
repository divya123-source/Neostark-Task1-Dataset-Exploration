# Task 5: Model Building and Training Summary

## Data and split

- Used the prepared Task 4 transformed data; preprocessing was not refitted.
- Training data: **80,000 rows × 98 features**.
- Testing data: **20,000 rows × 98 features**.
- Target: `selling_price_inr`; each model predicted **20,000** held-out test rows.
- The same Task 4 train/test observations and feature columns were used for all three models.

## Models and test-set results

- **Random Forest Regressor:** MAE ₹50,997; RMSE ₹83,434; R² 0.9538; training time 188.44 seconds.
- **Decision Tree Regressor:** MAE ₹72,654; RMSE ₹119,342; R² 0.9055; training time 8.08 seconds.
- **Linear Regression:** MAE ₹109,252; RMSE ₹167,428; R² 0.8141; training time 0.04 seconds.

MAE and RMSE are expressed in INR; smaller values are better. R² is a coefficient of determination; larger values are preferable, though it may be negative. These values are initial estimates on one held-out split and are not guarantees of future-market accuracy.

## Initial interpretation

Among these three initial baselines, Random Forest Regressor has the lowest test RMSE (₹83,434), with MAE ₹50,997 and R² 0.954. These scores describe this particular held-out test split and are not proof of performance on future market data. The models have not been hyperparameter-tuned; compare residual patterns and use the next task to improve validation and model selection.

No hyperparameter optimization was performed. Model selection and further validation belong to a later task.

## Leakage and verification

- Models were fitted with training features and targets only.
- Test features were used only for prediction; test targets were used only for evaluation.
- Preprocessing came from the already-fitted Task 4 pipeline and was not refitted.
- `car_id` and `selling_price_inr` are not included in the model feature matrix.
- Saved prediction metrics were independently recalculated; saved models were reloaded and produced matching test predictions.

## Files saved

- `actual_vs_predicted.csv`
- `model_performance_comparison.csv`
- `linear_regression_model.pkl`
- `decision_tree_regressor.pkl`
- `random_forest_regressor.pkl`
- `visualizations/01_actual_vs_predicted.png`
- `visualizations/02_model_performance_comparison.png`
- `visualizations/03_residual_distributions.png`

**Conclusion:** This task establishes three reproducible regression baselines and compares their test performance. It does not tune hyperparameters or claim final model readiness.

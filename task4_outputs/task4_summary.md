# Task 4: Feature Engineering and Model Preparation

## Dataset overview

- Input: `cleaned_used_car_dataset.csv`.
- Original shape: **100,000 rows × 15 columns**.
- Missing cells: **0**; exact duplicate rows: **0**.
- Target: `selling_price_inr`; target values were kept separate from all input features.

## Selected features and exclusions

- Numerical fields: `kilometers_driven, mileage_kmpl, engine_cc, max_power_bhp, seats` plus engineered `car_age`.
- Categorical fields: `brand, model, fuel_type, transmission, owner_type, seller_type, city`.
- `car_id` was excluded because it is an identifier without vehicle information and could encourage memorization.
- `selling_price_inr` was excluded from X and used only as y.
- `manufacturing_year` is transformed into `car_age = 2026 - manufacturing_year`; the fixed reference year is 2026 for reproducibility. The raw year is not separately passed into the transformed feature matrix.

## Split and preprocessing

- Split: **80% train / 20% test**, `random_state=42`, stratified into target-price quantile bins.
- Training records: **80,000**; test records: **20,000**.
- Numerical predictors: median imputation followed by `StandardScaler`.
- `car_age`: computed inside the preprocessing pipeline, then median-imputed and standardized.
- Categorical predictors: most-frequent imputation followed by `OneHotEncoder(handle_unknown='ignore')`.
- All imputers, category vocabularies, and scaling parameters were fitted on `X_train` only. The test data is transformed, never used to fit preprocessing.
- The saved pipeline expects a raw feature DataFrame with these columns: `manufacturing_year, kilometers_driven, mileage_kmpl, engine_cc, max_power_bhp, seats, brand, model, fuel_type, transmission, owner_type, seller_type, city`. It creates car age internally and safely ignores unseen nominal categories.

## Prepared matrix shapes

- `X_train`: **80,000 × 98** transformed features.
- `X_test`: **20,000 × 98** transformed features.
- `y_train`: **80,000 × 1**.
- `y_test`: **20,000 × 1**.

## Validation and leakage safeguards

All transformed features are finite numeric values; train and test have identical feature dimensions; the target and ID are absent from X; split row indices do not overlap; unseen categories transform successfully; and the reloaded Joblib pipeline transforms the test data. The cleaned input checksum remained unchanged. No prediction model was trained.

## Deliverables

- `X_train.csv`
- `X_test.csv`
- `y_train.csv`
- `y_test.csv`
- `preprocessing_pipeline.pkl`
- `feature_names.csv` (additional mapping of transformed columns)

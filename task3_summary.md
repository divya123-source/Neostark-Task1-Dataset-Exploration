# Task 3: Exploratory Data Analysis Summary

## Dataset overview

- Source: `cleaned_used_car_dataset.csv` in the project root.
- Shape: **100,000 rows × 15 columns**.
- Missing cells: **0**; exact duplicate rows: **0**.
- Selling-price target: `selling_price_inr` (INR).
- Numerical columns analyzed: manufacturing_year, kilometers_driven, mileage_kmpl, engine_cc, max_power_bhp, seats, selling_price_inr.
- Categorical columns analyzed: fuel_type, transmission, owner_type, seller_type, brand.

## Selling-price distribution

- Minimum: **₹70,000**; maximum: **₹4,647,000**.
- Mean: **₹462,185**; median: **₹349,000**; standard deviation: **₹390,144**.
- Skewness: **2.66**. The mean is above the median, consistent with a longer high-price tail.

## Numerical patterns and possible outliers

- **manufacturing_year:** skewness -0.00 — not strongly skewed by the |skew| ≥ 1 rule.
- **kilometers_driven:** skewness 7.62 — right-skewed.
- **mileage_kmpl:** skewness 0.01 — not strongly skewed by the |skew| ≥ 1 rule.
- **engine_cc:** skewness 0.48 — not strongly skewed by the |skew| ≥ 1 rule.
- **max_power_bhp:** skewness 0.44 — not strongly skewed by the |skew| ≥ 1 rule.
- **selling_price_inr:** skewness 2.66 — right-skewed.

IQR flags are screening indicators, not proof of incorrect data. The analysis retains every observation and does not cap or remove outliers.

- **selling_price_inr:** 4,789 observations (4.79%) lie outside the 1.5×IQR fences. These remain in the data.
- **kilometers_driven:** 4,352 observations (4.35%) lie outside the 1.5×IQR fences. These remain in the data.
- **mileage_kmpl:** 774 observations (0.77%) lie outside the 1.5×IQR fences. These remain in the data.
- **engine_cc:** 0 observations (0.00%) lie outside the 1.5×IQR fences. These remain in the data.
- **max_power_bhp:** 518 observations (0.52%) lie outside the 1.5×IQR fences. These remain in the data.

## Numerical relationships with selling price

- Strongest positive Pearson correlation among numerical predictors: **manufacturing_year (r = 0.668)**.
- Strongest negative Pearson correlation among numerical predictors: **kilometers_driven (r = -0.164)**.
- These are pairwise linear associations, not causal effects. Correlation alone does not capture nonlinear relationships or combinations of features.

## Feature-price relationships in the scatter plots

The scatter plots show the joint patterns for a reproducible sample of up to 30,000 cars. The following Pearson values use the full dataset:

- **manufacturing_year:** Pearson r = 0.668 (positive linear association).
- **kilometers_driven:** Pearson r = -0.164 (negative linear association).
- **mileage_kmpl:** Pearson r = 0.043 (positive linear association).
- **engine_cc:** Pearson r = 0.095 (positive linear association).
- **max_power_bhp:** Pearson r = 0.082 (positive linear association).

These coefficients summarize only linear association; visual spread and possible nonlinear patterns should also be considered.

## Categorical patterns

- Most frequent brand: **Maruti** (19,716 records).
- **Fuel Type:** highest observed group median is ₹405,000 for Electric (n=4,019); lowest is ₹289,000 for LPG (n=1,900).
- **Transmission:** highest observed group median is ₹363,000 for Automatic (n=27,829); lowest is ₹342,000 for Manual (n=72,171).
- **Owner Type:** highest observed group median is ₹364,000 for First Owner (n=67,026); lowest is ₹256,000 for Fourth & Above (n=1,987).
- **Seller Type:** highest observed group median is ₹370,000 for Trustmark Dealer (n=10,024); lowest is ₹344,000 for Individual (n=54,583).
- **Brand:** highest observed group median is ₹527,000 for Mahindra (n=8,387); lowest is ₹259,000 for Renault (n=5,185).

Group medians are unadjusted; different groups may have different model, age, usage, or condition mixes. Category comparisons should not be read as isolated effects.

## Implications for future prediction work

Manufacturing year and kilometers driven show the strongest numerical linear associations with price in this dataset. Engine capacity and maximum power may add useful information even though their individual Pearson correlations are smaller. Fuel type, transmission, owner history, seller type, brand, and model may capture categorical differences; future analysis should examine interactions and account for group sizes and vehicle mix. This EDA does not train a model or claim that any feature causes price differences.

## Deliverables and chart files

The notebook displays and exports seven PNG charts to `task3_visualizations/`: target distribution, numerical histograms, box plots, feature-price scatter plots, categorical counts, numerical correlation heatmap, and categorical median-price comparisons.

## Final conclusion

EDA provides a grounded view of the observed used-car dataset before predictive modeling. In these data, manufacturing year has the strongest positive linear association with selling price, while kilometers driven has the strongest negative linear association among the numerical predictors. Price distributions are right-skewed, and IQR flags identify a small set of potential outliers that have been retained. Categorical group differences are descriptive and unadjusted. These findings can guide later feature investigation and model evaluation, but they do not prove causation. No machine-learning model was trained, and no dataset rows were removed in this EDA.

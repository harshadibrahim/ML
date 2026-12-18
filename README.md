# 24-Hour River Level Forecasting with a Neural Network

Forecasts the water level of a river 24 hours ahead from the previous 24 hours of gauge readings, and compares the model with a simple "persistence" baseline.

## Data
- Source: USGS National Water Information System (NWIS), gauge height at site 03255000.
- About 345,000 readings at 15-minute intervals, starting December 2015 (`nwis.waterservices.usgs.gov.txt`).
- Gauge height ranges from 25.8 ft to 60.9 ft.

## Method
1. Load the tab-separated file, convert `gage_height` to numbers and `datetime` to timestamps, and sort by time.
2. Create 96 lag features (`lag_1` to `lag_96`, the previous 24 hours).
3. Create the target: the gauge height 96 steps (24 hours) later. Rows with missing values are dropped.
4. Split in time order (first 70% train, last 30% test) so the model never sees the future. Scale features and target to [0, 1] with `MinMaxScaler`, fitted on the training data only.
5. Train a scikit-learn `MLPRegressor` (hidden layers 64 and 32, ReLU, Adam, early stopping on loss).
6. Evaluate on the test set in feet with RMSE and R².
7. Compare with the persistence baseline (the forecast equals the current height).
8. Inspect feature importance (permutation importance) and the error at the flood peak.

## Results (test set)
| Model | RMSE (ft) |
|---|---|
| Persistence baseline | 1.49 |
| Neural network (96 lags) | 1.01 |

- R² of the neural network: 0.9625, which is 32% lower error than the baseline.
- The most recent lags (the last hour) are the most important features.
- At the highest level in the test set (60.91 ft) the model predicted 59.14 ft, an error of 1.77 ft.

## Limitations
- A single gauge and a single model type. No rainfall or upstream data is used.
- Large floods are rare, so peak accuracy is less certain than average accuracy.
- Ideas for improvement: LSTM/GRU or gradient boosting, rainfall features, uncertainty estimates.

## Run
```
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook flood_forecast.ipynb
```

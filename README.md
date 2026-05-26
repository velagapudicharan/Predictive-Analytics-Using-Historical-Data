# Predictive Analytics Using Historical Data

A hands-on Python project for **data-driven forecasting**: clean historical datasets, train regression and time-series models, evaluate accuracy, and visualize future trends.

## What You Will Learn

- **Data preprocessing**: handling missing values, outliers, chronological train/test splits, and time-based feature engineering (lags, rolling means, seasonality)
- **Regression models**: linear regression and random forest on engineered features
- **Time-series models**: Holt-Winters exponential smoothing (ETS) for trend and seasonality
- **Evaluation**: MAE, RMSE, MAPE, and R² on held-out future data
- **Visualization**: actual vs predicted, residuals, metric comparison, and forward forecasts

## Project Structure

```
historic/
├── main.py                 # Run the full pipeline
├── requirements.txt
├── data/
│   ├── generate_sample_data.py
│   └── historical_metrics.csv   # Created on first run
├── src/
│   ├── preprocess.py       # Cleaning & feature engineering
│   ├── models.py           # Linear, Random Forest, ETS
│   ├── evaluate.py         # Accuracy metrics
│   └── visualize.py        # Charts
└── outputs/                # Metrics, plots, forecast CSV
```

## Quick Start

```bash
cd historic
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python main.py
```

On first run, a sample **84-month** dataset is generated with trend, seasonality, marketing spend, and region labels. Replace `data/historical_metrics.csv` with your own data using the same columns:

| Column | Description |
|--------|-------------|
| `date` | Monthly timestamp (YYYY-MM-DD) |
| `value` | Target metric to forecast |
| `marketing_spend` | Optional numeric feature |
| `region` | Optional categorical feature |

## Models

| Model | Type | Use case |
|-------|------|----------|
| Linear Regression | Supervised regression | Interpretable baseline with time + lag features |
| Random Forest | Supervised regression | Non-linear patterns and feature interactions |
| Holt-Winters (ETS) | Time series | Univariate trend + seasonal forecasting |

## Outputs

After `python main.py`, check `outputs/`:

- `model_metrics.csv` — test-set accuracy per model
- `actual_vs_predicted.png` — holdout comparison
- `residuals_best_model.png` — error diagnostics
- `metrics_comparison.png` — bar charts of MAE / RMSE / MAPE
- `future_forecast.png` — 6-month ahead projection (ETS)
- `future_forecast.csv` — forecast values with dates

## Using Your Own Historical Data

1. Export CSV with `date`, `value`, and any extra numeric/categorical columns.
2. Place it at `data/historical_metrics.csv`.
3. Adjust `FORECAST_HORIZON` in `main.py` if you need a longer or shorter forecast.
4. Re-run `python main.py`.

## Next Steps

- Try **ARIMA** or **Prophet** for alternative time-series approaches
- Add cross-validation with rolling time windows
- Tune hyperparameters with `GridSearchCV` on the random forest
- Connect a live data source (API, database) for automated retraining

"""
Predictive Analytics Using Historical Data
------------------------------------------
End-to-end pipeline: clean data -> train models -> evaluate -> visualize forecasts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.evaluate import metrics_table, regression_metrics  # noqa: E402
from src.models import fit_ets, fit_linear_regression, fit_random_forest  # noqa: E402
from src.preprocess import prepare_datasets  # noqa: E402
from src.visualize import (  # noqa: E402
    plot_actual_vs_predicted,
    plot_forecast,
    plot_metrics_comparison,
    plot_residuals,
)

DATA_PATH = ROOT / "data" / "historical_metrics.csv"
OUTPUT_DIR = ROOT / "outputs"
FORECAST_HORIZON = 6


def ensure_data() -> Path:
    if not DATA_PATH.exists():
        from data.generate_sample_data import generate_monthly_series

        df = generate_monthly_series()
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"Generated sample dataset: {DATA_PATH}")
    return DATA_PATH


def run_pipeline() -> None:
    ensure_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and preprocessing historical data...")
    processed = prepare_datasets(DATA_PATH, test_ratio=0.2)

    train, test = processed.train, processed.test
    features = processed.feature_columns
    target = processed.target_column

    X_train = train[features].values
    y_train = train[target].values
    X_test = test[features].values
    y_test = test[target].values

    print(f"Train: {len(train)} rows | Test: {len(test)} rows | Features: {len(features)}")

    print("\nTraining models...")
    linear = fit_linear_regression(X_train, y_train, X_test)
    forest = fit_random_forest(X_train, y_train, X_test)
    ets = fit_ets(
        train_series=train[target],
        test_series=test[target],
        dates_train=train["date"],
        forecast_horizon=FORECAST_HORIZON,
    )

    models = [linear, forest, ets]
    metrics_rows = []

    print("\nTest-set accuracy:")
    print("-" * 60)
    for result in models:
        m = regression_metrics(y_test, result.test_pred)
        metrics_rows.append((result.name, m))
        print(
            f"{result.name:22s}  MAE={m['MAE']:7.2f}  RMSE={m['RMSE']:7.2f}  "
            f"MAPE={m['MAPE_%']:5.1f}%  R²={m['R2']:6.3f}"
        )

    metrics_df = metrics_table(metrics_rows)
    metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv")
    print(f"\nSaved metrics to {OUTPUT_DIR / 'model_metrics.csv'}")

    # Visualizations
    test_preds = {
        linear.name: pd.Series(linear.test_pred, index=test.index),
        forest.name: pd.Series(forest.test_pred, index=test.index),
        ets.name: pd.Series(ets.test_pred, index=test.index),
    }

    plot_actual_vs_predicted(
        dates=test["date"],
        y_true=test[target],
        predictions=test_preds,
        title="Test Set: Actual vs Predicted",
        out_path=OUTPUT_DIR / "actual_vs_predicted.png",
    )

    best_name = metrics_df["RMSE"].idxmin()
    best_preds = test_preds[best_name]
    plot_residuals(
        dates=test["date"],
        y_true=test[target],
        y_pred=best_preds,
        model_name=best_name,
        out_path=OUTPUT_DIR / "residuals_best_model.png",
    )

    plot_metrics_comparison(metrics_df, OUTPUT_DIR / "metrics_comparison.png")

    full_history = pd.concat([train, test], ignore_index=True)[["date", target]]
    if ets.forecast is not None:
        plot_forecast(
            history=full_history,
            forecast=ets.forecast,
            model_name=ets.name,
            out_path=OUTPUT_DIR / "future_forecast.png",
        )
        ets.forecast.to_csv(OUTPUT_DIR / "future_forecast.csv", index=False)

    # Save cleaned data snapshot for inspection
    pd.read_csv(DATA_PATH, parse_dates=["date"]).to_csv(
        OUTPUT_DIR / "cleaned_input_snapshot.csv", index=False
    )

    print(f"\nCharts and forecasts saved to: {OUTPUT_DIR}")
    print(f"Best model by RMSE: {best_name}")
    print("\nDone. Review outputs/ for plots, metrics, and 6-month forecast.")


if __name__ == "__main__":
    run_pipeline()

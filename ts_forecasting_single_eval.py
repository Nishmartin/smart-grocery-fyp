# ts_forecasting_full.py
import os
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from sklearn.metrics import mean_squared_error
from datetime import timedelta

# ---------- CONFIG ----------
DAILY_AGG_PATH = os.path.join("outputs", "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/daily_agg.csv")  # input
OUTPUT_DIR = os.path.join("outputs", "ts")
PRODUCT_NAME = "Banana"          # <--- change to forecast another product
TEST_DAYS = 30                   # holdout window for evaluation
ARIMA_ORDER = (5, 1, 2)          # fixed ARIMA order
USE_LOG = True                   # apply log1p transform before modeling
AUTOARIMA_SEASONAL_M = 7         # weekly seasonality for auto_arima
AUTOARIMA_MAX_P = 5
AUTOARIMA_MAX_Q = 5
RUN_PROPHET = True               # set False if prophet not desired
# --------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

def safe_mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = (y_true != 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def load_series(product_name, path=DAILY_AGG_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run generate_daily_agg first.")
    df = pd.read_csv(path, parse_dates=["date"])
    if 'product_name' not in df.columns:
        raise ValueError("daily_agg.csv must contain 'product_name' column.")
    prod = df[df["product_name"] == product_name].copy()
    if prod.empty:
        raise ValueError(f"No rows found for product '{product_name}' in {path}")
    s = prod.groupby("date", as_index=True)["daily_quantity"].sum().sort_index()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(idx, fill_value=0)
    s.index.name = "date"
    s = s.rename("sales")
    return s

def train_fixed_arima(train_series, order=ARIMA_ORDER):
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(train_series, order=order)
    fit = model.fit()
    return fit

def forecast_fixed_arima(fit, steps):
    fc = fit.forecast(steps=steps)
    return fc

def run_auto_arima(train_series, seasonal_m=AUTOARIMA_SEASONAL_M, max_p=AUTOARIMA_MAX_P, max_q=AUTOARIMA_MAX_Q):
    try:
        import pmdarima as pm
    except Exception as e:
        raise RuntimeError("pmdarima not installed.") from e
    stepwise = pm.auto_arima(
        train_series,
        start_p=0, start_q=0,
        max_p=max_p, max_q=max_q,
        seasonal=True, m=seasonal_m,
        d=None, D=1,
        trace=False,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True,
        information_criterion='aic'
    )
    return stepwise

def run_prophet(series, periods):
    try:
        from prophet import Prophet
    except Exception as e:
        raise RuntimeError("prophet not installed.") from e
    df = series.reset_index().rename(columns={'date':'ds', series.name:'y'})
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    return m, forecast

def save_forecast_csv(dates, forecast_vals, model_name, product_name):
    out_df = pd.DataFrame({"date": dates, "product_name": product_name, "forecast": np.round(forecast_vals, 3)})
    fname = os.path.join(OUTPUT_DIR, f"forecast_{model_name}_{product_name.replace(' ','_')}.csv")
    out_df.to_csv(fname, index=False)
    return fname

def plot_comparison(series, test_idx, forecasts_dict, product_name, outpath):
    plt.figure(figsize=(12,6))
    plt.plot(series.index, series.values, label='Historical', color='black')
    # plot each forecast; ensure we have consistent lengths
    colors = {"ARIMA_fixed":"red", "Auto_ARIMA":"orange", "Prophet":"green"}
    for model_name, fc in forecasts_dict.items():
        try:
            plt.plot(test_idx, fc, label=model_name, color=colors.get(model_name,'tab:blue'))
        except Exception:
            pass
    plt.axvline(test_idx[0] - pd.Timedelta(days=1), linestyle='--', color='gray', alpha=0.6)
    plt.legend()
    plt.title(f"{product_name} - Model comparison")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    print("Loading series for:", PRODUCT_NAME)
    series = load_series(PRODUCT_NAME)
    print(f"Series length: {len(series)} days; date range {series.index.min().date()} -> {series.index.max().date()}")

    if len(series) < TEST_DAYS + 30:
        print("Warning: series is short; results may be unstable.")

    # train/test split
    train = series.iloc[:-TEST_DAYS]
    test = series.iloc[-TEST_DAYS:]
    test_idx = test.index

    metrics_rows = []
    forecasts_for_plot = {}

    # transform
    if USE_LOG:
        print("Applying log1p transform for modeling stability")
        train_model = np.log1p(train)
    else:
        train_model = train.copy()

    # 1) Fixed ARIMA
    try:
        print("Training fixed ARIMA order", ARIMA_ORDER)
        arima_fit = train_fixed_arima(train_model, order=ARIMA_ORDER)
        arima_fc_model = forecast_fixed_arima(arima_fit, steps=TEST_DAYS)
        if USE_LOG:
            arima_fc = np.expm1(arima_fc_model)
        else:
            arima_fc = arima_fc_model
        arima_fc = pd.Series(arima_fc, index=test_idx)
        ar_rmse = sqrt(mean_squared_error(test.values, arima_fc.values))
        ar_mape = safe_mape(test.values, arima_fc.values)
        metrics_rows.append({"model":"ARIMA_fixed", "rmse": float(ar_rmse), "mape": float(ar_mape)})
        print(f"ARIMA_fixed RMSE={ar_rmse:.3f}, MAPE={ar_mape:.3f}")
        save_forecast_csv(test_idx, arima_fc.values, "ARIMA_fixed", PRODUCT_NAME)
        with open(os.path.join(OUTPUT_DIR, f"ARIMA_fixed_summary_{PRODUCT_NAME.replace(' ','_')}.txt"), "w") as f:
            f.write(str(arima_fit.summary()))
        forecasts_for_plot["ARIMA_fixed"] = arima_fc.values
    except Exception as e:
        print("Fixed ARIMA failed:", e)

    # 2) Auto-ARIMA
    try:
        print("Running auto_arima (pmdarima)...")
        auto = run_auto_arima(train_model, seasonal_m=AUTOARIMA_SEASONAL_M, max_p=AUTOARIMA_MAX_P, max_q=AUTOARIMA_MAX_Q)
        # auto.order and auto.seasonal_order are attributes (tuples) — do not call them
        try:
            seasonal = getattr(auto, "seasonal_order", None)
        except Exception:
            seasonal = None
        print("Auto-ARIMA chosen model:", getattr(auto, "order", None), "seasonal_order:", seasonal)
        auto_fc_model = auto.predict(n_periods=TEST_DAYS)
        if USE_LOG:
            auto_fc = np.expm1(auto_fc_model)
        else:
            auto_fc = auto_fc_model
        auto_fc = pd.Series(auto_fc, index=test_idx)
        ar_rmse = sqrt(mean_squared_error(test.values, auto_fc.values))
        ar_mape = safe_mape(test.values, auto_fc.values)
        metrics_rows.append({"model":"Auto_ARIMA", "rmse": float(ar_rmse), "mape": float(ar_mape)})
        print(f"Auto_ARIMA RMSE={ar_rmse:.3f}, MAPE={ar_mape:.3f}")
        save_forecast_csv(test_idx, auto_fc.values, "Auto_ARIMA", PRODUCT_NAME)
        # save summary if available
        try:
            ssum = auto.summary() if hasattr(auto, "summary") else repr(auto)
            with open(os.path.join(OUTPUT_DIR, f"Auto_ARIMA_summary_{PRODUCT_NAME.replace(' ','_')}.txt"), "w") as f:
                f.write(str(ssum))
        except Exception:
            pass
        forecasts_for_plot["Auto_ARIMA"] = auto_fc.values
    except Exception as e:
        print("Auto-ARIMA failed:", e)

    # 3) Prophet
    if RUN_PROPHET:
        try:
            print("Running Prophet...")
            model_prophet, forecast_prophet = run_prophet(series, periods=TEST_DAYS)
            # extract yhat for the test range
            yhat = forecast_prophet.set_index('ds')['yhat'].loc[test_idx.min():test_idx.max()]
            yhat = yhat.reindex(test_idx, fill_value=np.nan)
            prophet_rmse = sqrt(mean_squared_error(test.values, yhat.values))
            prophet_mape = safe_mape(test.values, yhat.values)
            metrics_rows.append({"model":"Prophet", "rmse": float(prophet_rmse), "mape": float(prophet_mape)})
            print(f"Prophet RMSE={prophet_rmse:.3f}, MAPE={prophet_mape:.3f}")
            save_forecast_csv(test_idx, yhat.values, "Prophet", PRODUCT_NAME)
            forecasts_for_plot["Prophet"] = yhat.values
            # save prophet full forecast
            forecast_prophet[['ds','yhat','yhat_lower','yhat_upper']].to_csv(os.path.join(OUTPUT_DIR, f"prophet_full_forecast_{PRODUCT_NAME.replace(' ','_')}.csv"), index=False)
        except Exception as e:
            print("Prophet step failed:", e)

    # 4) Save metrics comparison
    if metrics_rows:
        metrics_df = pd.DataFrame(metrics_rows)
    else:
        metrics_df = pd.DataFrame(columns=["model","rmse","mape"])
    metrics_csv = os.path.join(OUTPUT_DIR, f"metrics_comparison_{PRODUCT_NAME.replace(' ','_')}.csv")
    metrics_df.to_csv(metrics_csv, index=False)
    print("Saved metrics summary to", metrics_csv)
    print(metrics_df)

    # 5) Plot comparison
    plot_path = os.path.join(OUTPUT_DIR, f"plot_comparison_{PRODUCT_NAME.replace(' ','_')}.png")
    plot_comparison(series, test_idx, forecasts_for_plot, PRODUCT_NAME, plot_path)
    print("Saved comparison plot to", plot_path)

    print("All done. Forecast CSVs and metrics are in", OUTPUT_DIR)

if __name__ == "__main__":
    main()

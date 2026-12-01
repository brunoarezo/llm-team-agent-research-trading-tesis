import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 300, "int"),
    "slope_lag": (10, 60, "int"),
    "rsi_window": (5, 30, "int"),
    "rsi_entrada": (25.0, 45.0, "float"),
    "rsi_salida": (50.0, 70.0, "float"),
}


def _rsi(close, window):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def indicators(df, ma_long, slope_lag, rsi_window, rsi_entrada, rsi_salida):
    close = df["close"]

    sma_long = close.rolling(window=ma_long, min_periods=ma_long).mean()
    sma_long_lagged = sma_long.shift(slope_lag)
    slope = sma_long - sma_long_lagged

    rsi = _rsi(close, rsi_window)

    uptrend = (close > sma_long) & (slope > 0.0)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_long_lagged"] = sma_long_lagged
    out["slope"] = slope
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    return out


def generate_signals(df, ma_long, slope_lag, rsi_window, rsi_entrada, rsi_salida):
    ind = indicators(df, ma_long, slope_lag, rsi_window, rsi_entrada, rsi_salida)

    close = df["close"]
    sma_long = ind["sma_long"]
    rsi = ind["rsi"]
    uptrend = ind["uptrend"] > 0.5

    valid = sma_long.notna() & ind["sma_long_lagged"].notna() & rsi.notna()

    rsi_prev = rsi.shift(1)

    entries = valid & uptrend & (rsi < rsi_entrada) & (rsi_prev >= rsi_entrada)

    trend_broken = valid & (close < sma_long)
    rsi_exit = valid & (rsi > rsi_salida) & (rsi_prev <= rsi_salida)

    exits_signal = trend_broken | rsi_exit

    entries = entries.fillna(False).astype(bool)
    exits_signal = exits_signal.fillna(False).astype(bool)

    return entries, exits_signal
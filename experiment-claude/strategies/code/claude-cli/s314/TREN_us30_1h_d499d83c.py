import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 80, "int"),
    "rsi_umbral": (25.0, 50.0, "float"),
    "vol_ratio": (0.5, 0.95, "float"),
    "hold_max": (10, 60, "int"),
    "rsi_salida": (50.0, 70.0, "float"),
}


def _sma(series, n):
    return series.rolling(n, min_periods=n).mean()


def _rsi(series, n):
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(avg_gain != 0.0, 0.0)
    return rsi


def indicators(df, n_tendencia, rsi_umbral, vol_ratio, hold_max, rsi_salida):
    close = df["close"]
    volume = df["volume"]

    sma_trend = _sma(close, n_tendencia)
    slope_lag = max(int(n_tendencia / 4), 1)
    sma_trend_lag = sma_trend.shift(slope_lag)
    trend_up = (close > sma_trend) & (sma_trend > sma_trend_lag)

    sma20 = _sma(close, 20)
    rsi14 = _rsi(close, 14)

    pullback = (close < sma20) | (rsi14 < rsi_umbral)

    vol_recent = volume.rolling(3, min_periods=3).mean()
    vol_base = volume.rolling(50, min_periods=50).mean()
    low_participation = vol_recent < (vol_ratio * vol_base)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_lag"] = sma_trend_lag
    out["trend_up"] = trend_up.astype(float)
    out["sma20"] = sma20
    out["rsi14"] = rsi14
    out["pullback"] = pullback.astype(float)
    out["vol_recent"] = vol_recent
    out["vol_base"] = vol_base
    out["low_participation"] = low_participation.astype(float)
    out["long_setup"] = (trend_up & pullback & low_participation).astype(float)

    return out


def generate_signals(df, n_tendencia, rsi_umbral, vol_ratio, hold_max, rsi_salida):
    close = df["close"]

    sma_trend = _sma(close, n_tendencia)
    slope_lag = max(int(n_tendencia / 4), 1)
    sma_trend_lag = sma_trend.shift(slope_lag)
    trend_up = (close > sma_trend) & (sma_trend > sma_trend_lag)

    sma20 = _sma(close, 20)
    rsi14 = _rsi(close, 14)
    pullback = (close < sma20) | (rsi14 < rsi_umbral)

    volume = df["volume"]
    vol_recent = volume.rolling(3, min_periods=3).mean()
    vol_base = volume.rolling(50, min_periods=50).mean()
    low_participation = vol_recent < (vol_ratio * vol_base)

    valid = sma_trend.notna() & sma_trend_lag.notna() & sma20.notna() & rsi14.notna() & vol_recent.notna() & vol_base.notna()

    entries = trend_up & pullback & low_participation & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    recovery = (close > sma20) & (rsi14 > rsi_salida)
    trend_broken = close < sma_trend

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    recovery_arr = recovery.fillna(False).to_numpy()
    trend_broken_arr = trend_broken.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if recovery_arr[i] or trend_broken_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
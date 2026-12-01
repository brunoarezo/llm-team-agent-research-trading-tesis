import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (30, 220, "int"),
    "vol_lookback": (10, 70, "int"),
    "vol_pct_max": (40, 80, "float"),
    "vol_spike_pct": (80, 98, "float"),
    "max_hold": (20, 140, "int"),
}


def _realized_vol(close, vol_lookback):
    log_ret = np.log(close / close.shift(1))
    bars_per_year = 24.0 / 2.0 * 365.0  # barras de 2h por año
    vol = log_ret.rolling(vol_lookback).std() * math.sqrt(bars_per_year)
    return vol


def _expanding_percentile(series, min_periods=250):
    # Percentil (0-100) del valor actual respecto a toda la historia hasta esa
    # barra (inclusive), usando solo información pasada y presente.
    n = len(series)
    out = np.full(n, np.nan)
    values = series.values
    for i in range(n):
        if i + 1 < min_periods:
            continue
        window = values[: i + 1]
        window = window[~np.isnan(window)]
        if window.size == 0:
            continue
        current = values[i]
        if np.isnan(current):
            continue
        rank = (window <= current).sum()
        out[i] = 100.0 * rank / window.size
    return pd.Series(out, index=series.index)


def indicators(df, ma_len, vol_lookback, vol_pct_max, vol_spike_pct, max_hold):
    close = df["close"]

    sma = close.rolling(ma_len).mean()
    realized_vol = _realized_vol(close, vol_lookback)
    vol_percentile = _expanding_percentile(realized_vol, min_periods=250)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["vol_pct_max_level"] = float(vol_pct_max)
    out["vol_spike_pct_level"] = float(vol_spike_pct)
    out["above_ma"] = (close > sma).astype(float)
    out["max_hold"] = float(max_hold)
    return out


def generate_signals(df, ma_len, vol_lookback, vol_pct_max, vol_spike_pct, max_hold):
    close = df["close"]
    ind = indicators(df, ma_len, vol_lookback, vol_pct_max, vol_spike_pct, max_hold)

    sma = ind["sma"]
    vol_percentile = ind["vol_percentile"]

    above_ma = close > sma
    calm_vol = vol_percentile < vol_pct_max
    spike_vol = vol_percentile > vol_spike_pct
    below_ma = close < sma

    entry_signal = (above_ma & calm_vol).fillna(False)
    exit_signal_cond = (spike_vol | below_ma).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    entry_arr = entry_signal.values
    exit_cond_arr = exit_signal_cond.values

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_cond_arr[i] or bars_in_position >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
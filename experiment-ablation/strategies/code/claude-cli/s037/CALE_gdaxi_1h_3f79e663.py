import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "shock_mult": (0.7, 2.0, "float"),
    "trend_period": (50, 150, "int"),
    "stop_mult": (0.8, 2.5, "float"),
    "asian_lookback": (3, 10, "int"),
}


def indicators(df, atr_period, shock_mult, trend_period, stop_mult, asian_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_period).mean()

    asian_range = (high.rolling(asian_lookback).max()
                   - low.rolling(asian_lookback).min())

    sma_trend = close.rolling(trend_period).mean()

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == 2, index=df.index)
    is_exit_hour = pd.Series(hour == 9, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_range"] = asian_range
    out["range_vs_atr"] = asian_range / atr
    out["sma_trend"] = sma_trend
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)
    return out


def generate_signals(df, atr_period, shock_mult, trend_period, stop_mult, asian_lookback):
    ind = indicators(df, atr_period, shock_mult, trend_period, stop_mult, asian_lookback)
    close = df["close"]

    no_shock = ind["range_vs_atr"] < shock_mult
    uptrend = close > ind["sma_trend"]
    at_entry_hour = ind["is_entry_hour"] > 0.5
    at_exit_hour = ind["is_exit_hour"] > 0.5

    valid = ind["atr"].notna() & ind["asian_range"].notna() & ind["sma_trend"].notna()

    entries = at_entry_hour & no_shock & uptrend & valid
    entries = entries.fillna(False)

    # Stop intradía: precio cae por debajo de close_entrada - stop_mult*ATR
    # Se rastrea el ATR y el precio de entrada mientras la posición está abierta.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    close_vals = close.values
    entry_vals = entries.values
    exit_hour_vals = at_exit_hour.values
    atr_vals = ind["atr"].values

    for i in range(n):
        if in_position:
            stop_level = entry_price - stop_mult * entry_atr
            if close_vals[i] <= stop_level or exit_hour_vals[i]:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        elif entry_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]

    return entries, exits
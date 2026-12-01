import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (5, 30, "int"),
    "atr_slow": (40, 130, "int"),
    "exp_mult": (1.05, 1.6, "float"),
    "ma_len": (10, 60, "int"),
    "band_mult": (0.8, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_fast, atr_slow, exp_mult, ma_len, band_mult):
    tr = _true_range(df)

    atr_fast_series = tr.rolling(window=atr_fast, min_periods=atr_fast).mean()
    atr_slow_series = tr.rolling(window=atr_slow, min_periods=atr_slow).mean()

    vol_ratio = atr_fast_series / atr_slow_series

    bar_range = df["high"] - df["low"]
    prev_bar_range = bar_range.shift(1)

    sma_close = df["close"].rolling(window=ma_len, min_periods=ma_len).mean()
    lower_band = sma_close - band_mult * atr_fast_series

    expanded_regime = vol_ratio > exp_mult
    contracting = bar_range < prev_bar_range
    below_band = df["close"] < lower_band

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast"] = atr_fast_series
    out["atr_slow"] = atr_slow_series
    out["vol_ratio"] = vol_ratio
    out["bar_range"] = bar_range
    out["prev_bar_range"] = prev_bar_range
    out["sma_close"] = sma_close
    out["lower_band"] = lower_band
    out["expanded_regime"] = expanded_regime.astype(float)
    out["contracting"] = contracting.astype(float)
    out["below_band"] = below_band.astype(float)

    return out


def generate_signals(df, atr_fast, atr_slow, exp_mult, ma_len, band_mult):
    ind = indicators(df, atr_fast, atr_slow, exp_mult, ma_len, band_mult)

    valid = ind["atr_slow"].notna() & ind["sma_close"].notna() & ind["prev_bar_range"].notna()

    entries_raw = (
        (ind["vol_ratio"] > exp_mult)
        & (ind["bar_range"] < ind["prev_bar_range"])
        & (df["close"] < ind["lower_band"])
        & valid
    )

    entries = entries_raw.fillna(False)

    close = df["close"]
    sma_close = ind["sma_close"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    max_bars = 12

    close_vals = close.values
    sma_vals = sma_close.values
    entries_vals = entries.values

    exit_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            reached_mean = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            time_limit = bars_in_trade >= max_bars
            if reached_mean or time_limit:
                exit_vals[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_vals[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exit_vals, index=df.index)

    return entries, exits
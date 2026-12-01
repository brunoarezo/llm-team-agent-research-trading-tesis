import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (3, 12, "int"),
    "k_atr": (0.1, 1.5, "float"),
    "m_stop": (1.0, 4.0, "float"),
    "hold_bars": (4, 24, "int"),
    "vol_lookback": (20, 80, "int"),
}


def indicators(df, n_rango, k_atr, m_stop, hold_bars, vol_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    range_high = high.shift(1).rolling(n_rango, min_periods=n_rango).max()
    range_low = low.shift(1).rolling(n_rango, min_periods=n_rango).min()

    vol_median = volume.shift(1).rolling(vol_lookback, min_periods=vol_lookback).median()

    breakout_threshold = range_high + k_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["breakout_threshold"] = breakout_threshold
    out["vol_median"] = vol_median
    out["volume"] = volume

    return out


def generate_signals(df, n_rango, k_atr, m_stop, hold_bars, vol_lookback):
    ind = indicators(df, n_rango, k_atr, m_stop, hold_bars, vol_lookback)
    close = df["close"]

    valid = ind["range_high"].notna() & ind["atr14"].notna() & ind["vol_median"].notna()

    breakout_cond = (close > ind["breakout_threshold"]) & (ind["volume"] > ind["vol_median"]) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    range_low_at_entry = np.nan
    atr_at_entry = np.nan

    range_low_vals = ind["range_low"].values
    atr_vals = ind["atr14"].values
    close_vals = close.values
    breakout_vals = breakout_cond.values

    for i in range(len(df)):
        if not in_position:
            if breakout_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
                range_low_at_entry = range_low_vals[i]
                atr_at_entry = atr_vals[i]
        else:
            stop_price = entry_price - m_stop * atr_at_entry
            bars_held = i - entry_idx

            exit_signal = (
                close_vals[i] < range_low_at_entry
                or close_vals[i] < stop_price
                or bars_held >= hold_bars
            )

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                range_low_at_entry = np.nan
                atr_at_entry = np.nan

    return entries, exits
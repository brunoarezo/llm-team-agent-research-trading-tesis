import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "atr_len": (7, 30, "int"),
    "ext_mult": (1.0, 4.0, "float"),
    "rev_frac": (0.5, 0.9, "float"),
    "ma_exit": (10, 60, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, lookback, atr_len, ext_mult, rev_frac, ma_exit):
    atr = _atr(df, atr_len)

    rolling_low = df["low"].rolling(lookback, min_periods=lookback).min()
    is_lowest = (df["low"] <= rolling_low) & rolling_low.notna()

    close_lag = df["close"].shift(lookback)
    extension = (close_lag - df["close"]) / atr

    bar_range = df["high"] - df["low"]
    rev_pos = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    vol_median = df["volume"].rolling(100, min_periods=100).median()
    vol_active = df["volume"] > vol_median

    ma_exit_line = df["close"].rolling(ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_low"] = rolling_low
    out["is_lowest"] = is_lowest.astype(float)
    out["extension_atr"] = extension
    out["rev_frac_pos"] = rev_pos
    out["vol_median_100"] = vol_median
    out["vol_active"] = vol_active.astype(float)
    out["ma_exit_line"] = ma_exit_line

    return out


def generate_signals(df, lookback, atr_len, ext_mult, rev_frac, ma_exit):
    ind = indicators(df, lookback, atr_len, ext_mult, rev_frac, ma_exit)

    cond_lowest = ind["is_lowest"] > 0.5
    cond_extension = ind["extension_atr"] > ext_mult
    cond_absorption = ind["rev_frac_pos"] > rev_frac
    cond_volume = ind["vol_active"] > 0.5

    entries = cond_lowest & cond_extension & cond_absorption & cond_volume
    entries = entries.fillna(False)

    exits = df["close"] > ind["ma_exit_line"]
    exits = exits.fillna(False)

    return entries, exits
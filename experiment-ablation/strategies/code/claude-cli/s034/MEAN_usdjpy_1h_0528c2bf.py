import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_horas": (2, 8, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "lookback": (20, 200, "int"),
    "n_salida": (4, 20, "int"),
}


def indicators(df, n_horas, k_sigma, lookback, n_salida):
    close = df["close"]
    volume = df["volume"]

    ret_acum = close.pct_change(n_horas)
    std_ret = ret_acum.rolling(lookback, min_periods=lookback).std()
    vol_window = volume.rolling(n_horas, min_periods=n_horas).sum()
    median_vol = vol_window.rolling(lookback, min_periods=lookback).median()
    level_before_drop = close.shift(n_horas)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["std_ret"] = std_ret
    out["vol_window"] = vol_window
    out["median_vol"] = median_vol
    out["level_before_drop"] = level_before_drop
    return out


def generate_signals(df, n_horas, k_sigma, lookback, n_salida):
    close = df["close"]
    ind = indicators(df, n_horas, k_sigma, lookback, n_salida)

    hour = pd.Series(df.index.hour, index=df.index)
    cond_hour = hour.isin([19, 20])
    cond_price = ind["ret_acum"] < (-k_sigma * ind["std_ret"])
    cond_vol = ind["vol_window"] > ind["median_vol"]

    entries = (cond_hour & cond_price & cond_vol).fillna(False).astype(bool)

    bar_idx = pd.Series(np.arange(len(df)), index=df.index)
    entry_pos = pd.Series(
        np.where(entries.values, bar_idx.values, np.nan), index=df.index
    ).ffill()
    bars_since = bar_idx - entry_pos

    entry_level = ind["level_before_drop"].where(entries).ffill()

    exit_time = bars_since >= n_salida
    exit_recover = close >= entry_level
    exit_hard_cap = hour == 7

    has_open_ref = entry_pos.notna()
    exits = ((exit_time | exit_recover | exit_hard_cap) & has_open_ref).fillna(False).astype(bool)

    return entries, exits
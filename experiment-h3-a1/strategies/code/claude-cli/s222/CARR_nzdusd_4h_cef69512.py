import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "rank_n": (30, 120, "int"),
    "vol_pct": (0.10, 0.40, "float"),
    "trend_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_n, rank_n, vol_pct, trend_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()
    vol_threshold = realized_vol.rolling(window=rank_n, min_periods=rank_n).quantile(vol_pct)
    vol_median = realized_vol.rolling(window=rank_n, min_periods=rank_n).median()
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["vol_median"] = vol_median
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, vol_n, rank_n, vol_pct, trend_n, hold_max):
    ind = indicators(df, vol_n, rank_n, vol_pct, trend_n, hold_max)
    close = df["close"]

    low_vol = ind["realized_vol"] < ind["vol_threshold"]
    trend_ok = close > ind["sma_trend"]
    entries = (low_vol & trend_ok).fillna(False)

    vol_exit = (ind["realized_vol"] > ind["vol_median"]).fillna(False)

    # Barras transcurridas desde la última entrada (causal: solo usa
    # información pasada/actual mediante forward-fill de índices ya vistos).
    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.values, idx_arr, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - last_entry_idx
    has_entry_yet = last_entry_idx.notna()
    hold_exit = has_entry_yet & (bars_since_entry >= hold_max)

    exits = (vol_exit | hold_exit).fillna(False)

    return entries, exits
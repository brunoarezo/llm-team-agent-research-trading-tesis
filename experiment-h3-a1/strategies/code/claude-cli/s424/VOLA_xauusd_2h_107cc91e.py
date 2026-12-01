import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "comp_pct": (10, 45, "float"),
    "rank_window": (50, 400, "int"),
    "persist_bars": (1, 6, "int"),
    "exp_mult": (1.05, 2.0, "float"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, comp_pct, rank_window, persist_bars, exp_mult):
    atr = _atr(df, atr_len)

    pct_threshold = atr.rolling(window=rank_window, min_periods=rank_window).quantile(
        comp_pct / 100.0
    )
    median_level = atr.rolling(window=rank_window, min_periods=rank_window).median()

    is_compressed = atr < pct_threshold
    persist_count = is_compressed.rolling(window=persist_bars, min_periods=persist_bars).sum()
    compression_signal = persist_count >= persist_bars

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["pct_threshold"] = pct_threshold
    out["median_level"] = median_level
    out["is_compressed"] = is_compressed
    out["persist_count"] = persist_count
    out["compression_signal"] = compression_signal
    out["exp_mult"] = exp_mult
    return out


def generate_signals(df, atr_len, comp_pct, rank_window, persist_bars, exp_mult):
    ind = indicators(df, atr_len, comp_pct, rank_window, persist_bars, exp_mult)
    atr = ind["atr"]
    compression_signal = ind["compression_signal"].fillna(False)
    median_level = ind["median_level"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_atr = np.nan

    comp_arr = compression_signal.to_numpy()
    atr_arr = atr.to_numpy()
    median_arr = median_level.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        current_atr = atr_arr[i]
        current_median = median_arr[i]

        if in_position:
            if np.isnan(current_atr):
                continue
            expanded = current_atr > entry_atr * exp_mult
            above_median = (not np.isnan(current_median)) and (current_atr > current_median)
            if expanded or above_median:
                exits_arr[i] = True
                in_position = False
                entry_atr = np.nan
        else:
            if comp_arr[i] and not np.isnan(current_atr):
                entries_arr[i] = True
                in_position = True
                entry_atr = current_atr

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
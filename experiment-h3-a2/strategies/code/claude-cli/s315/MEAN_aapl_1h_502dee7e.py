import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "mult_vol": (1.2, 3.0, "float"),
    "close_pos_thr": (0.1, 0.4, "float"),
    "hold_max": (3, 20, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, k_atr, mult_vol, close_pos_thr, hold_max):
    atr = _atr(df, atr_n)
    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)
    ret = df["close"] / df["close"].shift(1) - 1.0
    drop_thr = -k_atr * atr / df["close"].shift(1)
    vol_ma = df["volume"].rolling(20, min_periods=20).mean()
    vol_ratio = df["volume"] / vol_ma.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["drop_thr"] = drop_thr
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, atr_n, k_atr, mult_vol, close_pos_thr, hold_max):
    ind = indicators(df, atr_n, k_atr, mult_vol, close_pos_thr, hold_max)

    n = len(df)
    day = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(
        pd.to_datetime(df.index)
    ).dt.normalize().values

    day_series = pd.Series(day, index=df.index)
    is_last_of_day = day_series != day_series.shift(-1)
    is_last_of_day = is_last_of_day.fillna(True)

    cond_close_pos = ind["close_pos"] < close_pos_thr
    cond_drop = ind["ret"] < ind["drop_thr"]
    cond_vol = ind["vol_ratio"] > mult_vol
    valid = ind["atr"].notna() & ind["close_pos"].notna() & ind["vol_ratio"].notna()

    entries_raw = cond_close_pos & cond_drop & cond_vol & valid & (~is_last_of_day)
    entries_raw = entries_raw.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    high = df["high"].values
    atr_vals = ind["atr"].values
    entries_raw_vals = entries_raw.values

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    prior_max = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                start = max(0, i - hold_max)
                if i > start:
                    window_high = np.nanmax(high[start:i])
                else:
                    window_high = np.nan
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_atr = atr_vals[i]
                prior_max = window_high
                entries[df.index[i]] = True
        else:
            bars_held = i - entry_idx
            stop_level = entry_low - 1.0 * entry_atr if not np.isnan(entry_atr) else np.nan
            cond_target = (not np.isnan(prior_max)) and (close[i] > prior_max)
            cond_time = bars_held >= hold_max
            cond_stop = (not np.isnan(stop_level)) and (close[i] < stop_level)

            if cond_target or cond_time or cond_stop:
                exits[df.index[i]] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                prior_max = np.nan

    return entries, exits
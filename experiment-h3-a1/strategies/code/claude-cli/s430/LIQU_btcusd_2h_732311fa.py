import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_len": (2, 6, "int"),
    "drop_pct": (1.0, 4.0, "float"),
    "vol_ratio": (0.5, 1.2, "float"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, drop_len, drop_pct, vol_ratio, hold_bars):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    cum_ret = close.pct_change(drop_len) * 100.0

    vol_mean_window = volume.rolling(drop_len).mean()
    vol_median_500 = volume.rolling(500, min_periods=50).median()
    vol_ratio_actual = vol_mean_window / vol_median_500

    close_shift = close.shift(drop_len)
    recovered = close >= close_shift

    exhausted = close > low

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["vol_mean_window"] = vol_mean_window
    out["vol_median_500"] = vol_median_500
    out["vol_ratio_actual"] = vol_ratio_actual
    out["close_shift_drop_len"] = close_shift
    out["recovered"] = recovered
    out["exhausted"] = exhausted

    return out


def generate_signals(df, drop_len, drop_pct, vol_ratio, hold_bars):
    ind = indicators(df, drop_len, drop_pct, vol_ratio, hold_bars)

    cond_drop = ind["cum_ret"] <= -drop_pct
    cond_vol = ind["vol_ratio_actual"] <= vol_ratio
    cond_exhausted = ind["exhausted"]

    raw_entry = (cond_drop & cond_vol & cond_exhausted).fillna(False)

    close = df["close"]
    close_shift = ind["close_shift_drop_len"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_level = np.nan

    idx = df.index
    n = len(idx)

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_level = close_shift.iloc[i]
        else:
            bars_since = i - entry_idx
            recovered_now = (not pd.isna(entry_level)) and (close.iloc[i] >= entry_level)
            time_exit = bars_since >= hold_bars
            if recovered_now or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_level = np.nan

    return entries, exits
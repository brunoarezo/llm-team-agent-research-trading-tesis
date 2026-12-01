import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 80, "int"),
    "atr_n": (5, 40, "int"),
    "entry_k": (1.0, 3.5, "float"),
    "exit_k": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _normalized_dev(df, ma_n, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    r = (close - ma) / atr.replace(0, np.nan)
    return r, atr


def indicators(df_a, df_b, ma_n, atr_n, entry_k, exit_k, hold_max):
    r_a, atr_a = _normalized_dev(df_a, ma_n, atr_n)
    r_b, atr_b = _normalized_dev(df_b, ma_n, atr_n)

    idx = df_a.index.union(df_b.index)
    r_a = r_a.reindex(idx)
    r_b = r_b.reindex(idx)

    d = r_a - r_b

    vol_prev = df_a["volume"].shift(1)
    vol_median = vol_prev.rolling(100, min_periods=100).median()
    vol_active = vol_prev > vol_median

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "d": d,
            "atr_a": atr_a.reindex(idx),
            "atr_b": atr_b.reindex(idx),
            "vol_prev": vol_prev.reindex(idx),
            "vol_median": vol_median.reindex(idx),
            "vol_active": vol_active.reindex(idx).fillna(False),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ma_n, atr_n, entry_k, exit_k, hold_max):
    ind = indicators(df_a, df_b, ma_n, atr_n, entry_k, exit_k, hold_max)
    d = ind["d"]
    vol_active = ind["vol_active"]

    valid = d.notna()

    raw_long_entry = (d < -entry_k) & vol_active & valid
    raw_short_entry = (d > entry_k) & vol_active & valid
    exit_zone = (d.abs() < exit_k) & valid

    n = len(d)
    entries_long = pd.Series(False, index=d.index)
    exits_long = pd.Series(False, index=d.index)
    entries_short = pd.Series(False, index=d.index)
    exits_short = pd.Series(False, index=d.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    d_values = d.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    exit_zone_vals = exit_zone.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short.iat[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = exit_zone_vals[i] or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long.iat[i] = True
                else:
                    exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short
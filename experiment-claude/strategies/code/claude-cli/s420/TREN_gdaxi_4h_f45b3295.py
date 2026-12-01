import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (40, 260, "int"),
    "persist_len": (8, 40, "int"),
    "persist_frac": (0.5, 0.9, "float"),
    "trail_atr": (1.5, 5.5, "float"),
}


def indicators(df, ma_len, persist_len, persist_frac, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    above = (close > ma).astype(float)
    frac_above = above.rolling(persist_len, min_periods=persist_len).mean()

    atr_len = max(int(round(ma_len / 4)), 2)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["frac_above"] = frac_above
    out["atr"] = atr
    out["close_vs_ma"] = close - ma
    return out


def generate_signals(df, ma_len, persist_len, persist_frac, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    above = (close > ma).astype(float)
    frac_above = above.rolling(persist_len, min_periods=persist_len).mean()

    atr_len = max(int(round(ma_len / 4)), 2)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    valid = ma.notna() & frac_above.notna() & atr.notna()

    entry_cond = valid & (frac_above >= persist_frac) & (close > ma)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = np.nan

    close_vals = close.values
    ma_vals = ma.values
    frac_vals = frac_above.values
    atr_vals = atr.values
    entry_vals = entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    exit_frac_threshold = 1.0 - persist_frac

    for i in range(n):
        c = close_vals[i]
        m = ma_vals[i]
        f = frac_vals[i]
        a = atr_vals[i]

        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                running_max_close = c
        else:
            if c > running_max_close:
                running_max_close = c

            persist_exit = (not np.isnan(m)) and (not np.isnan(f)) and (c < m) and (f < exit_frac_threshold)

            trail_exit = False
            if not np.isnan(a):
                trail_stop_level = running_max_close - trail_atr * a
                if c < trail_stop_level:
                    trail_exit = True

            if persist_exit or trail_exit:
                exits_arr[i] = True
                in_position = False
                running_max_close = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
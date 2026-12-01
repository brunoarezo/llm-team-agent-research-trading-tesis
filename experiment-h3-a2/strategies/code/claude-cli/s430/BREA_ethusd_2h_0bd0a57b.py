import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 80, "int"),
    "expansion_mult": (1.2, 3.5, "float"),
    "cierre_pos": (0.5, 0.95, "float"),
    "hold_max": (5, 60, "int"),
    "trail_atr": (1.0, 6.0, "float"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return tr, atr


def indicators(df, atr_len, expansion_mult, cierre_pos, hold_max, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr, atr = _atr(df, atr_len)
    atr_prev = atr.shift(1)

    rango = (high - low).replace(0, np.nan)
    cierre_rel = (close - low) / rango

    max_close_prev = close.rolling(atr_len, min_periods=atr_len).max().shift(1)

    expansion_ratio = tr / atr_prev

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_prev": atr_prev,
            "expansion_ratio": expansion_ratio,
            "cierre_rel": cierre_rel,
            "max_close_prev": max_close_prev,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, expansion_mult, cierre_pos, hold_max, trail_atr):
    ind = indicators(df, atr_len, expansion_mult, cierre_pos, hold_max, trail_atr)

    high = df["high"]
    close = df["close"]

    cond_expansion = ind["expansion_ratio"] > expansion_mult
    cond_cierre = ind["cierre_rel"] >= cierre_pos
    cond_nuevo_max = ind["close"] > ind["max_close_prev"]

    valid = ind["atr_prev"].notna() & ind["max_close_prev"].notna() & ind["cierre_rel"].notna()

    entries = (cond_expansion & cond_cierre & cond_nuevo_max & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr_arr = ind["atr_prev"].to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()

    in_pos = False
    entry_idx = -1
    peak_high = -np.inf
    current_atr = np.nan

    for i in range(n):
        if in_pos:
            if high_arr[i] > peak_high:
                peak_high = high_arr[i]

            bars_held = i - entry_idx
            trail_level = peak_high - trail_atr * current_atr
            hit_trail = (not np.isnan(trail_level)) and (close_arr[i] < trail_level)
            hit_time = bars_held >= hold_max

            if hit_trail or hit_time:
                exits.iloc[i] = True
                in_pos = False
                peak_high = -np.inf
                current_atr = np.nan

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            peak_high = high_arr[i]
            current_atr = atr_arr[i]

    return entries, exits
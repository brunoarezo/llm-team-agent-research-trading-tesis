import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia1": (0, 4, "int"),
    "dia2": (0, 4, "int"),
    "trend_ma": (10, 100, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, dia1, dia2, trend_ma, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)

    is_new_day = weekday != weekday.shift(1)
    is_target_day = weekday.isin([dia1, dia2])
    is_session_open_bar = is_new_day & is_target_day

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["weekday"] = weekday
    out["is_session_open_bar"] = is_session_open_bar.astype(float)
    out["above_trend"] = (close > ma).astype(float)
    return out


def generate_signals(df, dia1, dia2, trend_ma, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, dia1, dia2, trend_ma, hold_bars, stop_atr)
    ma = ind["ma"]
    atr = ind["atr"]
    is_session_open_bar = ind["is_session_open_bar"].astype(bool)

    above_trend = close > ma

    entries = is_session_open_bar & above_trend & ma.notna() & atr.notna()

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)

    entry_low = low.values
    close_vals = close.values
    atr_vals = atr.values

    for pos in entry_positions:
        stop_level = entry_low[pos] - stop_atr * atr_vals[pos]

        target_pos = pos + hold_bars
        stop_hit_pos = None

        end_scan = min(target_pos, n - 1)
        for j in range(pos + 1, end_scan + 1):
            if close_vals[j] < stop_level:
                stop_hit_pos = j
                break

        if stop_hit_pos is not None:
            exits.iloc[stop_hit_pos] = True
        elif target_pos < n:
            exits.iloc[target_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits
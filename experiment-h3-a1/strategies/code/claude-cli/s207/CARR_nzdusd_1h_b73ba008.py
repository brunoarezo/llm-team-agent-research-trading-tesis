import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "atr_n": (5, 30, "int"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (4, 36, "int"),
}


def indicators(df, hora_entrada, atr_n, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_avg = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    tr_median_ref = tr_avg.rolling(window=100, min_periods=100).median()
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    stop_level = low.shift(1).rolling(window=atr_n, min_periods=atr_n).min()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "tr_avg": tr_avg,
            "tr_median_ref": tr_median_ref,
            "sma": sma,
            "stop_level": stop_level,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, atr_n, ma_n, hold_bars):
    ind = indicators(df, hora_entrada, atr_n, ma_n, hold_bars)
    close = df["close"]

    is_rollover_hour = ind["hour"] == hora_entrada
    contained_range = ind["tr_avg"] < ind["tr_median_ref"]
    carry_intact = close > ind["sma"]

    raw_entry = (
        is_rollover_hour
        & contained_range
        & carry_intact
        & ind["tr_avg"].notna()
        & ind["tr_median_ref"].notna()
        & ind["sma"].notna()
        & ind["stop_level"].notna()
    )

    n = len(df)
    close_vals = close.to_numpy()
    stop_vals = ind["stop_level"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    current_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            if close_vals[i] < current_stop or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                continue

        if not in_position and raw_entry_vals[i]:
            entries[i] = True
            in_position = True
            entry_bar = i
            current_stop = stop_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
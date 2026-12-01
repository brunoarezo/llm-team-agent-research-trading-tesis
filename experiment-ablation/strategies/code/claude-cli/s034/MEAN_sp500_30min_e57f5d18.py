import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 35, "int"),
    "k": (1.0, 3.0, "float"),
    "close_quartile": (0.10, 0.40, "float"),
    "n_bars_exit": (3, 15, "int"),
    "stop_mult": (0.2, 0.8, "float"),
}


def indicators(df, atr_period, k, close_quartile, n_bars_exit, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    bar_range = high - low
    safe_range = bar_range.replace(0, np.nan)

    range_ratio = bar_range / atr
    close_pos = (close - low) / safe_range

    vol_median = volume.rolling(atr_period, min_periods=atr_period).median()
    vol_ratio = volume / vol_median

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k, close_quartile, n_bars_exit, stop_mult):
    ind = indicators(df, atr_period, k, close_quartile, n_bars_exit, stop_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index

    # Filtro de sesión de contado EE.UU. (09:30 - 16:00), asumiendo timestamps
    # ya expresados en hora de mercado (naive o tz-aware local).
    try:
        times = idx.time
        session_mask = pd.Series(
            [
                ((t.hour > 9) or (t.hour == 9 and t.minute >= 30)) and (t.hour < 16)
                for t in times
            ],
            index=idx,
        )
    except Exception:
        session_mask = pd.Series(True, index=idx)

    raw_entry = (
        (ind["range_ratio"] > k)
        & (ind["close_pos"] < close_quartile)
        & (ind["vol_ratio"] > 1.0)
        & (ind["bar_range"] > 0)
        & ind["atr"].notna()
        & ind["close_pos"].notna()
        & ind["vol_ratio"].notna()
        & session_mask
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    raw_entry_arr = raw_entry.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    in_position = False
    entry_high = np.nan
    stop_level = np.nan
    bars_since_entry = 0

    n = len(df)
    for i in range(n):
        if in_position:
            bars_since_entry += 1
            exit_now = False

            if close_arr[i] > entry_high:
                exit_now = True
            elif close_arr[i] < stop_level:
                exit_now = True
            elif bars_since_entry >= n_bars_exit:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                stop_level = np.nan
                bars_since_entry = 0
        else:
            if raw_entry_arr[i] and not math.isnan(atr_arr[i]):
                entries_arr[i] = True
                in_position = True
                entry_high = high_arr[i]
                stop_level = low_arr[i] - stop_mult * atr_arr[i]
                bars_since_entry = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits
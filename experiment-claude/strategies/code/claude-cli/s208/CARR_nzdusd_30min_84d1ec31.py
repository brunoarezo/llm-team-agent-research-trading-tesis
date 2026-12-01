import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "atr_n": (5, 30, "int"),
    "k_rango": (0.5, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_entrada, atr_n, k_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = tr.rolling(atr_n, min_periods=atr_n).mean()

    daily_tr_mean = tr.resample("D").mean()
    daily_tr_mean_shifted = daily_tr_mean.shift(1)
    median20_daily = daily_tr_mean_shifted.rolling(20, min_periods=5).median()

    day_index = df.index.normalize()
    median20_intraday = median20_daily.reindex(day_index)
    median20_intraday.index = df.index

    roll_min_close = close.rolling(atr_n, min_periods=atr_n).min()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_avg"] = atr_avg
    out["median20_atr"] = median20_intraday
    out["roll_min_close"] = roll_min_close
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, atr_n, k_rango, hold_bars):
    ind = indicators(df, hora_entrada, atr_n, k_rango, hold_bars)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour_match = ind["hour"] == hora_entrada
    range_contained = ind["atr_avg"] < (k_rango * ind["median20_atr"])
    above_min = df["close"] > ind["roll_min_close"]

    valid = ind["atr_avg"].notna() & ind["median20_atr"].notna() & ind["roll_min_close"].notna()
    entry_cond = hour_match & range_contained & above_min & valid

    entry_positions = np.where(entry_cond.values)[0]
    close_vals = df["close"].values
    stop_level_vals = ind["roll_min_close"].values

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue

        entries.iloc[pos] = True
        stop_level = stop_level_vals[pos]

        planned_exit = min(pos + hold_bars, n - 1)
        exit_pos = planned_exit
        for j in range(pos + 1, planned_exit + 1):
            if close_vals[j] < stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits
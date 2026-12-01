import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "range_mult": (1.2, 3.0, "float"),
    "pct_rank": (0.05, 0.35, "float"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, lookback, k, range_mult, pct_rank, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    ret_std = log_ret.rolling(lookback).std()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(lookback).mean()

    roll_min = low.rolling(lookback).min()
    roll_max = high.rolling(lookback).max()
    range_span = (roll_max - roll_min).replace(0, np.nan)
    close_pos = (close - roll_min) / range_span

    roll_mean_close = close.rolling(lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["ret_std"] = ret_std
    out["true_range"] = tr
    out["atr"] = atr
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["close_pos"] = close_pos
    out["roll_mean_close"] = roll_mean_close
    return out


def generate_signals(df, lookback, k, range_mult, pct_rank, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, lookback, k, range_mult, pct_rank, hold_max)

    excess_down = ind["log_ret"] < (-k * ind["ret_std"])
    expanded_range = ind["true_range"] > (range_mult * ind["atr"])
    positional_extreme = ind["close_pos"] < pct_rank

    signal_bar = excess_down & expanded_range & positional_extreme
    signal_bar = signal_bar.fillna(False)

    # Entrada en la apertura de la barra siguiente al cierre de la señal
    entries = signal_bar.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_bar_low = np.nan
    entry_atr = np.nan

    close_vals = close.values
    low_vals = low.values
    mean_vals = ind["roll_mean_close"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values

    stop_atr = 1.5  # componente fijo del stop; la variabilidad la aporta atr_vals y entry_bar_low

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            mean_reverted = (not np.isnan(mean_vals[i])) and close_vals[i] > mean_vals[i]
            stop_hit = (not np.isnan(entry_atr)) and close_vals[i] < (entry_bar_low - stop_atr * entry_atr)
            timed_out = bars_held >= hold_max

            if mean_reverted or stop_hit or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_low = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            # barra de señal es la anterior (i-1); su mínimo y el ATR vigente en ella
            if i - 1 >= 0:
                entry_bar_low = low_vals[i - 1]
                entry_atr = atr_vals[i - 1]
            else:
                entry_bar_low = low_vals[i]
                entry_atr = atr_vals[i]

    entries = entries & (~exits)

    return entries, exits
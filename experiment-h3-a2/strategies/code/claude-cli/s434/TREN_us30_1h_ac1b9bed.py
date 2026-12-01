import pandas as pd
import numpy as np

PARAM_SPACE = {
    "persist_bars": (10, 100, "int"),
    "persist_frac": (0.50, 0.70, "float"),
    "exit_frac": (0.35, 0.55, "float"),
    "atr_bars": (10, 100, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, persist_bars, persist_frac, exit_frac, atr_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    up_move = (close > close.shift(1)).astype(float)

    up_fraction = up_move.rolling(window=persist_bars, min_periods=persist_bars).mean()

    close_lag = close.shift(persist_bars)
    close_return = close - close_lag

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_bars, min_periods=atr_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["up_fraction"] = up_fraction
    out["close_return"] = close_return
    out["atr"] = atr
    return out


def generate_signals(df, persist_bars, persist_frac, exit_frac, atr_bars, atr_mult):
    close = df["close"]
    ind = indicators(df, persist_bars, persist_frac, exit_frac, atr_bars, atr_mult)

    up_fraction = ind["up_fraction"]
    close_return = ind["close_return"]
    atr = ind["atr"]

    valid = up_fraction.notna() & close_return.notna() & atr.notna()

    entry_cond = (up_fraction > persist_frac) & (close_return > 0) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = np.nan

    close_vals = close.values
    up_frac_vals = up_fraction.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                running_max_close = close_vals[i]
        else:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            exit_frac_trigger = (not np.isnan(up_frac_vals[i])) and (up_frac_vals[i] < exit_frac)

            trailing_trigger = False
            if not np.isnan(atr_vals[i]):
                drawdown = running_max_close - close_vals[i]
                trailing_trigger = drawdown > (atr_mult * atr_vals[i])

            if exit_frac_trigger or trailing_trigger:
                exits_arr[i] = True
                in_position = False
                running_max_close = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "atr_period": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, n, k, atr_period, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    sma = close.rolling(n).mean()
    std = close.rolling(n).std()
    upper = sma + k * std
    lower = sma - k * std

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    ret = close - prev_close

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "upper": upper,
            "lower": lower,
            "atr": atr,
            "ret": ret,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, atr_period, hold_max, stop_atr):
    ind = indicators(df, n, k, atr_period, hold_max, stop_atr)
    close = df["close"]

    sma = ind["sma"]
    lower = ind["lower"]
    atr = ind["atr"]
    ret = ind["ret"]
    close_pos = ind["close_pos"]

    ret_mult = 1.5
    pos_frac = 0.66

    entry_cond = (
        (close < lower)
        & (ret < -ret_mult * atr)
        & (close_pos > pos_frac)
        & sma.notna()
        & atr.notna()
        & ret.notna()
        & close_pos.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_held = 0

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values

    n_bars = len(df)
    entries_vals = np.zeros(n_bars, dtype=bool)
    exits_vals = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        c = close_vals[i]
        if not in_position:
            if entry_cond_vals[i]:
                entries_vals[i] = True
                in_position = True
                entry_price = c
                bars_held = 0
        else:
            bars_held += 1
            s = sma_vals[i]
            a = atr_vals[i]

            exit_now = False
            if not np.isnan(s) and c > s:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(a) and c < entry_price - stop_atr * a:
                exit_now = True

            if exit_now:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "grid_div": (1, 10, "int"),
    "approach_bars": (6, 42, "int"),
    "atr_stop": (2.0, 4.0, "float"),
    "max_hold": (12, 48, "int"),
}


def indicators(df, grid_div, approach_bars, atr_stop, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_prev = close.shift(1)
    close_prev_safe = close_prev.where(close_prev > 0)

    step = (10 ** np.floor(np.log10(close_prev_safe))) / float(grid_div)
    level = (np.floor(close_prev_safe / step) + 1) * step

    below_level = close < level
    approach_ok = (
        below_level.rolling(window=int(approach_bars), min_periods=int(approach_bars))
        .sum()
        == approach_bars
    )
    # "approach_ok" above incluye la barra actual; necesitamos que las
    # approach_bars barras PREVIAS (sin contar la actual) hayan estado por
    # debajo del nivel, usando el nivel vigente en cada una de ellas.
    below_level_prev = below_level.shift(1)
    approach_ok_prior = (
        below_level_prev.rolling(window=int(approach_bars), min_periods=int(approach_bars))
        .sum()
        == approach_bars
    )

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    breakout = (close > level) & approach_ok_prior

    out = pd.DataFrame(index=df.index)
    out["step"] = step
    out["level"] = level
    out["below_level"] = below_level.astype(float)
    out["approach_ok_prior"] = approach_ok_prior.astype(float)
    out["atr"] = atr
    out["breakout"] = breakout.astype(float)

    return out


def generate_signals(df, grid_div, approach_bars, atr_stop, max_hold):
    close = df["close"]
    ind = indicators(df, grid_div, approach_bars, atr_stop, max_hold)

    level = ind["level"]
    atr = ind["atr"]
    breakout = ind["breakout"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    highest_since_entry = -np.inf
    entry_level = None

    valid_entry_cond = breakout & atr.notna() & level.notna()

    for i in range(n):
        if not in_position:
            if i > 0 and valid_entry_cond.iloc[i - 1]:
                # Señal generada al cierre de la barra i-1; se entra en la
                # apertura de la barra i (barra actual, i es la "siguiente").
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_level = level.iloc[i - 1]
                highest_since_entry = df["high"].iloc[i]
        else:
            highest_since_entry = max(highest_since_entry, df["high"].iloc[i])
            c = close.iloc[i]
            cur_atr = atr.iloc[i]

            failed_breakout = (entry_level is not None) and (c < entry_level)

            trailing_stop = False
            if not np.isnan(cur_atr):
                stop_price = highest_since_entry - atr_stop * cur_atr
                trailing_stop = c < stop_price

            held_bars = i - entry_idx
            time_stop = held_bars >= int(max_hold)

            if failed_breakout or trailing_stop or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                highest_since_entry = -np.inf
                entry_level = None

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 6, "int"),
    "pullback_n": (2, 20, "int"),
    "hold_bars": (2, 20, "int"),
    "take_pct": (0.3, 5.0, "float"),
}


def indicators(df, entry_dow, pullback_n, hold_bars, take_pct):
    close = df["close"]
    pullback_return = close.pct_change(pullback_n)
    weekday = pd.Series(df.index.dayofweek, index=df.index, dtype=float)
    is_target_weekday = (weekday == float(entry_dow)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["pullback_return"] = pullback_return
    out["weekday"] = weekday
    out["is_target_weekday"] = is_target_weekday
    return out


def generate_signals(df, entry_dow, pullback_n, hold_bars, take_pct):
    close = df["close"]
    n = len(df)

    pullback_return = close.pct_change(pullback_n)
    weekday = df.index.dayofweek

    # Condicion de entrada: dia de la semana objetivo + debilidad reciente
    # (retorno acumulado de las ultimas pullback_n barras negativo).
    raw_entry = (weekday == entry_dow) & (pullback_return.values < 0.0)
    raw_entry = np.nan_to_num(raw_entry.astype(float), nan=0.0).astype(bool)

    close_vals = close.to_numpy()
    take_frac = take_pct / 100.0

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cum_ret = (close_vals[i] / entry_price) - 1.0
            if bars_held >= hold_bars or cum_ret >= take_frac:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
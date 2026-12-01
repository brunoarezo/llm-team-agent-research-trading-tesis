import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "lookback_bars": (3, 12, "int"),
    "hold_bars": (3, 12, "int"),
    "tp_pct": (0.005, 0.03, "float"),
}


def indicators(df, hora_entrada, lookback_bars, hold_bars, tp_pct):
    close = df["close"]
    ret_prev = close / close.shift(lookback_bars) - 1.0
    hora = df.index.hour
    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["hora"] = hora
    out["is_hora_entrada"] = (hora == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, lookback_bars, hold_bars, tp_pct):
    close = df["close"]
    ind = indicators(df, hora_entrada, lookback_bars, hold_bars, tp_pct)

    ret_prev = ind["ret_prev"]
    is_hora = ind["hora"] == hora_entrada

    entry_cond = is_hora & (ret_prev < 0)
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.values
    entry_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            tp_hit = close_vals[i] >= entry_price * (1.0 + tp_pct)
            time_exit = bars_held >= hold_bars
            if tp_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits
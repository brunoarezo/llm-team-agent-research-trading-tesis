import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 16, "int"),
    "n_ret": (1, 6, "int"),
    "hold_bars": (4, 10, "int"),
}

def indicators(df, hora_entrada, n_ret, hold_bars):
    ret_prev = df["close"].pct_change(n_ret)
    hora = df.index.hour
    es_barra_entrada = (hora == hora_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["es_barra_entrada"] = es_barra_entrada
    return out

def generate_signals(df, hora_entrada, n_ret, hold_bars):
    ind = indicators(df, hora_entrada, n_ret, hold_bars)

    ret_prev = ind["ret_prev"]
    es_barra_entrada = ind["es_barra_entrada"] == 1

    condicion_impulso = (ret_prev <= 0) & ret_prev.notna()

    entries = es_barra_entrada & condicion_impulso
    entries = entries.fillna(False)

    n = len(df)
    idx_entries = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)
    idx_exit = idx_entries + hold_bars
    idx_exit = idx_exit[idx_exit < n]
    exits_arr[idx_exit] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "k_barras": (2, 12, "int"),
    "hold_h": (24, 72, "int"),
    "stop_pct": (2.0, 15.0, "float"),
}


def indicators(df, hora_entrada, k_barras, hold_h, stop_pct):
    close = df["close"]

    hora = df.index.hour
    dow = df.index.dayofweek  # viernes = 4

    es_viernes_hora = ((dow == 4) & (hora == hora_entrada)).astype(int)

    ret_prev_k = close.pct_change(k_barras)

    out = pd.DataFrame(index=df.index)
    out["hora"] = hora
    out["dow"] = dow
    out["es_viernes_hora"] = es_viernes_hora
    out["ret_prev_k"] = ret_prev_k

    return out


def generate_signals(df, hora_entrada, k_barras, hold_h, stop_pct):
    close = df["close"]
    n = len(df)

    hora = df.index.hour
    dow = df.index.dayofweek

    ret_prev_k = close.pct_change(k_barras)

    es_viernes_hora = (dow == 4) & (hora == hora_entrada)
    condicion_reduccion = ret_prev_k < 0

    entries_base = es_viernes_hora & condicion_reduccion
    entries_base = entries_base.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entry_idx = np.flatnonzero(entries_base.values)

    entry_price = None
    entry_pos = None

    i = 0
    pos_open = False

    for pos in range(n):
        if not pos_open:
            if entries_base.iloc[pos]:
                entries.iloc[pos] = True
                pos_open = True
                entry_pos = pos
                entry_price = close_vals[pos]
        else:
            bars_elapsed = pos - entry_pos
            price_now = close_vals[pos]
            hit_stop = price_now <= entry_price * (1 - stop_pct / 100.0)
            hit_time = bars_elapsed >= hold_h

            if hit_stop or hit_time:
                exits.iloc[pos] = True
                pos_open = False
                entry_price = None
                entry_pos = None

    return entries, exits
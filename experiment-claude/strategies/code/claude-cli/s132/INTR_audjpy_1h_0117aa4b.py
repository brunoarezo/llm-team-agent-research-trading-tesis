import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "n_barras_previas": (2, 12, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_entrada, n_barras_previas, hold_bars):
    ret_prev = df["close"].pct_change(n_barras_previas)
    es_hora_entrada = (df.index.hour == hora_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, n_barras_previas, hold_bars):
    ind = indicators(df, hora_entrada, n_barras_previas, hold_bars)

    es_hora_entrada = ind["es_hora_entrada"] == 1
    debilidad_previa = ind["ret_prev"] < 0

    entries = (es_hora_entrada & debilidad_previa).fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars

    exits = np.zeros(n, dtype=bool)
    valid = exit_positions < n
    exits[exit_positions[valid]] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits
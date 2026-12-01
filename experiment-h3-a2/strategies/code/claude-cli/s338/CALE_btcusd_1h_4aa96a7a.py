import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (5, 6, "int"),
    "ventana_ret": (3, 24, "int"),
    "max_ret_previo": (0.0, 0.05, "float"),
    "hold_bars": (6, 48, "int"),
}


def indicators(df, dia_entrada, ventana_ret, max_ret_previo, hold_bars):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    ret_previo = df["close"].pct_change(ventana_ret)
    es_dia_entrada = (dow == dia_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["ret_previo"] = ret_previo
    out["es_dia_entrada"] = es_dia_entrada
    return out


def generate_signals(df, dia_entrada, ventana_ret, max_ret_previo, hold_bars):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    ret_previo = df["close"].pct_change(ventana_ret)

    es_dia = dow == dia_entrada
    es_primera_barra_del_dia = es_dia & ~es_dia.shift(1).fillna(False)

    condicion_ret = ret_previo < max_ret_previo

    entries = (es_primera_barra_del_dia & condicion_ret).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = pd.Series(False, index=df.index)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions[exit_positions < n]
    exits.iloc[valid] = True

    return entries, exits
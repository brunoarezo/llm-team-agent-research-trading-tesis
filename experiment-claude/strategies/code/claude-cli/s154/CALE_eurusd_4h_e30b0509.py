import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (1, 3, "int"),
    "ventana_barras": (3, 12, "int"),
    "ret_max": (-0.0005, 0.003, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, dia_entrada, ventana_barras, ret_max, hold_bars):
    close = df["close"]

    # Retorno acumulado de las 'ventana_barras' barras cerradas previas,
    # calculado sobre datos ya cerrados (sin usar la barra actual).
    ret_ventana = (close.shift(1) / close.shift(1 + ventana_barras)) - 1.0

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Marca de primera barra 4h de cada día (para localizar apertura del día).
    dia_cambia = dow != dow.shift(1)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["ret_ventana"] = ret_ventana
    out["primera_barra_dia"] = dia_cambia
    return out


def generate_signals(df, dia_entrada, ventana_barras, ret_max, hold_bars):
    ind = indicators(df, dia_entrada, ventana_barras, ret_max, hold_bars)

    condicion_entrada = (
        (ind["dow"] == dia_entrada)
        & ind["primera_barra_dia"]
        & (ind["ret_ventana"] <= ret_max)
        & ind["ret_ventana"].notna()
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits
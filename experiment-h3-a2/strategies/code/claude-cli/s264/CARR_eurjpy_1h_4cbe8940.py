import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "n_rango": (3, 12, "int"),
    "k_calma": (0.5, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, n_rango, k_calma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)
    rango_medio_corto = rango.rolling(n_rango).mean()
    rango_medio_largo = rango.rolling(4 * n_rango).mean()

    desplazamiento = (close - close.shift(n_rango)).abs()

    umbral_calma = k_calma * rango_medio_largo

    out = pd.DataFrame(index=df.index)
    out["rango_medio_corto"] = rango_medio_corto
    out["rango_medio_largo"] = rango_medio_largo
    out["umbral_calma"] = umbral_calma
    out["desplazamiento"] = desplazamiento
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, n_rango, k_calma, hold_bars):
    ind = indicators(df, hora_entrada, n_rango, k_calma, hold_bars)

    condicion_rango = ind["rango_medio_corto"] < ind["umbral_calma"]
    condicion_desplazamiento = ind["desplazamiento"] < ind["umbral_calma"]
    condicion_hora = ind["hora"] == hora_entrada

    datos_validos = (
        ind["rango_medio_corto"].notna()
        & ind["umbral_calma"].notna()
        & ind["desplazamiento"].notna()
    )

    entries = condicion_hora & condicion_rango & condicion_desplazamiento & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits
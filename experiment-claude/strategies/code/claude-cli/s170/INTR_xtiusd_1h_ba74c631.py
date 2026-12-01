import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_act": (5, 40, "int"),
    "umbral_act": (1.2, 3.0, "float"),
    "pos_cierre": (0.55, 0.95, "float"),
    "pos_cierre_salida": (0.05, 0.45, "float"),
}


def indicators(df, n_act, umbral_act, pos_cierre, pos_cierre_salida):
    volume = df["volume"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    vol_mean = volume.rolling(n_act, min_periods=n_act).mean()
    ratio_actividad = volume / vol_mean

    rango = high - low
    rango_mean = rango.rolling(n_act, min_periods=n_act).mean()

    rango_seguro = rango.replace(0, np.nan)
    close_pos = (close - low) / rango_seguro

    out = pd.DataFrame(
        {
            "ratio_actividad": ratio_actividad,
            "close_pos": close_pos,
            "rango": rango,
            "rango_mean": rango_mean,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_act, umbral_act, pos_cierre, pos_cierre_salida):
    ind = indicators(df, n_act, umbral_act, pos_cierre, pos_cierre_salida)

    ratio_actividad = ind["ratio_actividad"]
    close_pos = ind["close_pos"]
    rango = ind["rango"]
    rango_mean = ind["rango_mean"]

    cond_entrada_prev = (
        (ratio_actividad > umbral_act)
        & (close_pos > pos_cierre)
        & (rango > rango_mean)
    )

    cond_salida_espejo_prev = (ratio_actividad > 1.0) & (close_pos < pos_cierre_salida)

    entradas = cond_entrada_prev.shift(1).fillna(False).astype(bool)
    salida_espejo = cond_salida_espejo_prev.shift(1).fillna(False).astype(bool)

    entry_low = df["low"].where(entradas).ffill()
    salida_stop = (df["close"] < entry_low).fillna(False)

    salidas = (salida_espejo | salida_stop).fillna(False).astype(bool)

    entradas = entradas.reindex(df.index).fillna(False).astype(bool)
    salidas = salidas.reindex(df.index).fillna(False).astype(bool)

    return entradas, salidas
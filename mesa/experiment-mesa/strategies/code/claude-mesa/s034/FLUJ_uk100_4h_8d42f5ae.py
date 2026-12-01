import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_ventana": (6, 18, "int"),
    "umbral_entrada": (0.55, 0.85, "float"),
    "umbral_salida": (0.35, 0.60, "float"),
    "hold_max": (4, 20, "int"),
}


def _subserie_sesion(df):
    """Subserie S: barras cuya hora de bróker pertenece a {8, 12}, en orden
    cronológico. Devuelve el índice original (timestamps) de esas barras,
    ordenado."""
    horas = df.index.hour
    mascara = (horas == 8) | (horas == 12)
    return df.index[mascara]


def indicators(df, n_ventana, umbral_entrada, umbral_salida, hold_max):
    idx_sesion = _subserie_sesion(df)

    close_sub = df.loc[idx_sesion, "close"]

    # b[i] = 1 si close[i] > close[i-1] dentro de la subserie reindexada,
    # 0 en cualquier otro caso (incluido empate). b[0] = 0 por definición
    # (close_sub.shift(1) en la primera posición es NaN -> comparación False -> 0.0).
    b_sub = (close_sub > close_sub.shift(1)).astype(float)

    # cuota[i]: media móvil de b sobre los últimos n_ventana elementos de S,
    # incluyendo el propio elemento i, denominador siempre n_ventana.
    # No hay señal antes del índice n_ventana-1 de la subserie.
    cuota_sub = b_sub.rolling(window=n_ventana, min_periods=n_ventana).mean()

    out = pd.DataFrame(index=df.index, columns=["b", "cuota"], dtype=float)
    out.loc[idx_sesion, "b"] = b_sub.values
    out.loc[idx_sesion, "cuota"] = cuota_sub.values

    return out


def generate_signals(df, n_ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df, n_ventana, umbral_entrada, umbral_salida, hold_max)

    idx_sesion = _subserie_sesion(df)
    cuota_sub = ind.loc[idx_sesion, "cuota"].to_numpy()

    n = len(idx_sesion)
    entradas_sub = np.zeros(n, dtype=bool)
    salidas_sub = np.zeros(n, dtype=bool)

    en_posicion = False
    pos_entrada = -1

    for i in range(n):
        q = cuota_sub[i]
        if not en_posicion:
            if not math.isnan(q) and q >= umbral_entrada:
                entradas_sub[i] = True
                en_posicion = True
                pos_entrada = i
        else:
            # Solo se evalúa salida para j > e (posición de entrada).
            if i > pos_entrada:
                condicion_cuota = (not math.isnan(q)) and (q <= umbral_salida)
                condicion_tope = i >= (pos_entrada + hold_max)
                if condicion_cuota or condicion_tope:
                    salidas_sub[i] = True
                    en_posicion = False
                    pos_entrada = -1

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.loc[idx_sesion] = entradas_sub
    exits.loc[idx_sesion] = salidas_sub

    return entries, exits
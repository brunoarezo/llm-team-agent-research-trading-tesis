import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (15, 110, "int"),
    "umbral_mom": (0.015, 0.12, "float"),
    "hold_max": (8, 60, "int"),
}


def indicators(df, n_mom, umbral_mom, hold_max):
    close = df["close"]

    mom_entrada = close / close.shift(n_mom) - 1.0
    umbral_entrada_nivel = close.shift(n_mom) * (1.0 + umbral_mom)

    mom_salida = close / close.shift(8) - 1.0
    umbral_salida_nivel = close.shift(8) * (1.0 - 0.015)

    out = pd.DataFrame(index=df.index)
    out["mom_entrada"] = mom_entrada
    out["umbral_entrada_nivel"] = umbral_entrada_nivel
    out["mom_salida"] = mom_salida
    out["umbral_salida_nivel"] = umbral_salida_nivel
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, n_mom, umbral_mom, hold_max):
    close = df["close"]
    n = len(df)

    close_shift_n = close.shift(n_mom)
    cond_entrada_raw = close >= close_shift_n * (1.0 + umbral_mom)
    cond_entrada_raw = cond_entrada_raw.fillna(False)

    close_shift_8 = close.shift(8)
    cond_reversion_raw = close < close_shift_8 * (1.0 - 0.015)
    cond_reversion_raw = cond_reversion_raw.fillna(False)

    es_operable = df.index.hour != 0

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    cond_entrada_vals = cond_entrada_raw.values
    cond_reversion_vals = cond_reversion_raw.values
    operable_vals = np.asarray(es_operable)

    en_posicion = False
    barra_entrada = -1
    hold_min = 6

    for t in range(n):
        if not en_posicion:
            if operable_vals[t] and cond_entrada_vals[t]:
                entradas[t] = True
                en_posicion = True
                barra_entrada = t
        else:
            barras_en_posicion = t - barra_entrada
            if not operable_vals[t]:
                continue
            if barras_en_posicion < hold_min:
                continue
            agotamiento = (t - barra_entrada) >= hold_max
            if cond_reversion_vals[t] or agotamiento:
                salidas[t] = True
                en_posicion = False
                barra_entrada = -1

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)
    return entradas, salidas
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_min": (8, 40, "int"),
    "n_caida": (4, 20, "int"),
    "n_vol": (10, 60, "int"),
    "umbral_caida": (1.0, 4.0, "float"),
}


def indicators(df, n_min, n_caida, n_vol, umbral_caida):
    close = df["close"]

    nivel_medio = close.rolling(n_min).mean()
    minimo_reciente = close.rolling(n_min).min()
    es_minimo = (close <= minimo_reciente)

    ret = close.pct_change()
    ret_acumulado = close.pct_change(n_caida)
    vol = ret.rolling(n_vol).std()

    caida_normalizada = ret_acumulado / vol.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["nivel_medio"] = nivel_medio
    out["minimo_reciente"] = minimo_reciente
    out["es_minimo"] = es_minimo.astype(float)
    out["ret_acumulado"] = ret_acumulado
    out["vol"] = vol
    out["caida_normalizada"] = caida_normalizada
    return out


def generate_signals(df, n_min, n_caida, n_vol, umbral_caida):
    close = df["close"]

    ind = indicators(df, n_min, n_caida, n_vol, umbral_caida)
    caida_normalizada = ind["caida_normalizada"]
    nivel_medio = ind["nivel_medio"]
    es_minimo = ind["es_minimo"] > 0.5

    condicion_entrada = es_minimo & (caida_normalizada < -umbral_caida)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = None

    close_vals = close.values
    nivel_vals = nivel_medio.values
    caida_vals = caida_normalizada.values
    cond_vals = condicion_entrada.values

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
        else:
            recuperado = (not np.isnan(nivel_vals[i])) and (close_vals[i] >= nivel_vals[i])

            ret_desde_entrada = (close_vals[i] / precio_entrada) - 1.0 if precio_entrada else np.nan
            vol_actual = ind["vol"].values[i]
            rotura_estructural = False
            if not np.isnan(vol_actual) and vol_actual > 0 and not np.isnan(ret_desde_entrada):
                rotura_estructural = (ret_desde_entrada / vol_actual) < -2 * umbral_caida

            if recuperado or rotura_estructural:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = None

    return entries, exits
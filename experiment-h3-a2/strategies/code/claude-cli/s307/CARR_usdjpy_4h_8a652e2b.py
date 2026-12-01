import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 100, "int"),
    "n_ef": (10, 40, "int"),
    "ef_min": (0.2, 0.6, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, n_tendencia, n_ef, ef_min, hold_max):
    close = df["close"]

    media_larga = close.rolling(n_tendencia).mean()

    desplazamiento_neto = (close - close.shift(n_ef)).abs()
    recorrido_total = close.diff().abs().rolling(n_ef).sum()
    eficiencia = desplazamiento_neto / recorrido_total.replace(0, np.nan)

    retornos = close.pct_change()
    vol_realizada = retornos.rolling(n_ef).std()
    vol_mediana = vol_realizada.rolling(n_tendencia).median()

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["eficiencia"] = eficiencia
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    out["ef_min"] = ef_min
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_tendencia, n_ef, ef_min, hold_max):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_ef, ef_min, hold_max)

    sobre_media = close > ind["media_larga"]
    eficiencia_alta = ind["eficiencia"] > ef_min
    vol_baja = ind["vol_realizada"] < ind["vol_mediana"]

    condicion_entrada = sobre_media & eficiencia_alta & vol_baja
    condicion_entrada = condicion_entrada.fillna(False)

    bajo_media = close < ind["media_larga"]
    eficiencia_baja = ind["eficiencia"] < (ef_min / 2)
    condicion_salida_regla = (bajo_media | eficiencia_baja).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entrada_vals = condicion_entrada.values
    salida_vals = condicion_salida_regla.values

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits
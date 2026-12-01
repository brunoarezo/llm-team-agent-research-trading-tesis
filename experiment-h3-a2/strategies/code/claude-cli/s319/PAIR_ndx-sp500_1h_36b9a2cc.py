import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "m_salto": (2, 12, "int"),
    "hold_max": (4, 48, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"] / df_b["close"])


def indicators(df_a, df_b, ventana, z_in, z_out, m_salto, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desv

    delta_m = log_ratio - log_ratio.shift(m_salto)
    umbral_salto = desv * np.sqrt(m_salto)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["delta_m"] = delta_m
    out["umbral_salto"] = umbral_salto
    out["salto_rapido_bajista"] = delta_m < (-1.0 * umbral_salto)
    out["salto_rapido_alcista"] = delta_m > (1.0 * umbral_salto)
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, m_salto, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, m_salto, hold_max)
    zscore = ind["zscore"]

    valido = zscore.notna() & ind["delta_m"].notna() & ind["umbral_salto"].notna()

    cond_barato = (zscore < -z_in) & ind["salto_rapido_bajista"] & valido
    cond_caro = (zscore > z_in) & ind["salto_rapido_alcista"] & valido

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = zscore.values
    barato_vals = cond_barato.values
    caro_vals = cond_caro.values
    valido_vals = valido.values

    for i in range(n):
        z = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if not valido_vals[i] or np.isnan(z):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif z >= -z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if not valido_vals[i] or np.isnan(z):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif z <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
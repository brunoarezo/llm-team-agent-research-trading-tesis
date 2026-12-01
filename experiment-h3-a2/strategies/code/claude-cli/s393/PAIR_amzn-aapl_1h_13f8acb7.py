import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_z": (20, 220, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 0.8, "float"),
    "hold_max": (5, 50, "int"),
    "cuantil_vol": (0.5, 1.0, "float"),
}


def indicators(df_a, df_b, vent_z, umbral_z, umbral_salida, hold_max, cuantil_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=vent_z, min_periods=vent_z).mean()
    desv = spread.rolling(window=vent_z, min_periods=vent_z).std()
    z = (spread - media) / desv

    desv_q = desv.rolling(window=500, min_periods=vent_z).quantile(cuantil_vol)
    filtro_vol = desv <= desv_q

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_q"] = desv_q
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, vent_z, umbral_z, umbral_salida, hold_max, cuantil_vol):
    ind = indicators(df_a, df_b, vent_z, umbral_z, umbral_salida, hold_max, cuantil_vol)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cond_entrada_largo = z_valid & filtro_vol & (z < -umbral_z)
    cond_entrada_corto = z_valid & filtro_vol & (z > umbral_z)
    cond_salida = z_valid & (z.abs() < umbral_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_el = cond_entrada_largo.values
    cond_ec = cond_entrada_corto.values
    cond_sal = cond_salida.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_el[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif cond_ec[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cond_sal[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_sal[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
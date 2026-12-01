import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_min_pct": (0.1, 0.9, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_min_pct):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    vol_mediana = desv.expanding(min_periods=ventana).median()
    vol_umbral = vol_mediana * vol_min_pct

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_umbral"] = vol_umbral
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, vol_min_pct):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_min_pct)
    idx = ind.index

    z = ind["z"]
    desv_ok = ind["desv"] > ind["vol_umbral"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & desv_ok

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    n = len(idx)

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if (not np.isnan(zi) and zi >= 0.0) or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (not np.isnan(zi) and zi <= 0.0) or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and vi:
            if zi < -umbral_z:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
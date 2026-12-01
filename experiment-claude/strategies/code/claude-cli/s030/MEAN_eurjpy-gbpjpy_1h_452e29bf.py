import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (40, 250, "int"),
    "umbral_z": (0.8, 3.0, "float"),
    "umbral_vol_ratio": (1.5, 4.0, "float"),
    "max_hold": (10, 100, "int"),
    "umbral_stop": (2.5, 5.0, "float"),
}


def _zscore_components(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    vol_mediana = desv.rolling(500, min_periods=ventana).median()
    vol_ratio = desv / vol_mediana
    return spread, media, desv, z, vol_ratio


def indicators(df_a, df_b, ventana, umbral_z, umbral_vol_ratio, max_hold, umbral_stop):
    spread, media, desv, z, vol_ratio = _zscore_components(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["vol_ratio"] = vol_ratio
    out["filtro_vol_ok"] = vol_ratio <= umbral_vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_vol_ratio, max_hold, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_vol_ratio, max_hold, umbral_stop)
    z = ind["zscore"]
    filtro_ok = ind["filtro_vol_ok"]
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valid = z.notna() & filtro_ok

    # Señales crudas de entrada (spread barato -> largo spread; spread caro -> corto spread)
    entra_largo_raw = z_valid & (z < -umbral_z)
    entra_corto_raw = z_valid & (z > umbral_z)

    z_vals = z.values
    entra_largo_vals = entra_largo_raw.values
    entra_corto_vals = entra_corto_raw.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if zi_valid and zi >= 0:
                salir = True
            elif zi_valid and zi < -umbral_stop:
                salir = True
            elif barras_en_pos >= max_hold:
                salir = True
            if salir:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if zi_valid and zi <= 0:
                salir = True
            elif zi_valid and zi > umbral_stop:
                salir = True
            elif barras_en_pos >= max_hold:
                salir = True
            if salir:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entra_largo_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entra_corto_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
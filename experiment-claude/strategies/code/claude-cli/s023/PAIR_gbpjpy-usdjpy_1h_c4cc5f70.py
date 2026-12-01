import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_z": (1.2, 3.2, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "mult_vol": (0.5, 2.5, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max, mult_vol):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    vol_mediana = df_a["volume"].rolling(ventana, min_periods=ventana).median()
    vol_ok = df_a["volume"] > (mult_vol * vol_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)
    out["vol_mediana"] = vol_mediana
    out["vol_ok"] = vol_ok
    out["umbral_z"] = umbral_z
    out["salida_z"] = salida_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, hold_max, mult_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max, mult_vol)

    z = ind["z"]
    z_prev = ind["z_prev"]
    vol_ok = ind["vol_ok"].fillna(False)

    validos = z.notna() & z_prev.notna()

    cruce_abajo = (z < -umbral_z) & (z_prev >= -umbral_z)
    cruce_arriba = (z > umbral_z) & (z_prev <= umbral_z)

    entradas_largo = (cruce_abajo & vol_ok & validos).fillna(False)
    entradas_corto = (cruce_arriba & vol_ok & validos).fillna(False)

    # Exclusividad estricta entre señales de entrada
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    reversion = (z.abs() < salida_z) & validos

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    largo_arr = entradas_largo.to_numpy()
    corto_arr = entradas_corto.to_numpy()
    rev_arr = reversion.to_numpy()
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if rev_arr[i] or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if rev_arr[i] or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif corto_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(sal_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
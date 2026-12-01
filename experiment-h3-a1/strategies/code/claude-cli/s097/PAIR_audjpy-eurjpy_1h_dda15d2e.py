import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, mult_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    rango_a = (df_a["high"] - df_a["low"])
    rango_prev = rango_a.shift(1)
    rango_media = rango_a.rolling(window=20, min_periods=20).mean().shift(1)
    actividad = rango_prev / rango_media.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["rango_prev"] = rango_prev
    out["rango_media"] = rango_media
    out["actividad"] = actividad
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, mult_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, mult_vol, hold_max)
    z = ind["z"]
    actividad = ind["actividad"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & actividad.notna()
    cond_flujo = actividad > mult_vol

    señal_barato = valido & cond_flujo & (z < -umbral_z)
    señal_caro = valido & cond_flujo & (z > umbral_z)
    señal_cierre = valido & (z.abs() < umbral_salida_z)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = señal_barato.values
    caro_vals = señal_caro.values
    cierre_vals = señal_cierre.values
    valido_vals = valido.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 1:
            barras_en_pos += 1
            if cierre_vals[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cierre_vals[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i] and not caro_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i] and not barato_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
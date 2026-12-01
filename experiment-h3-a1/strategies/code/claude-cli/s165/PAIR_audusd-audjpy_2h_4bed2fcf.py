import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "amplitud_min": (0.3, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, amplitud_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv

    desv_media_larga = desv.rolling(window=250, min_periods=ventana).mean()
    amplitud_ok = desv >= (amplitud_min * desv_media_larga)

    umbral_emergencia = umbral_z + 1.5

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["desv_media_larga"] = desv_media_larga
    out["amplitud_ok"] = amplitud_ok
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["umbral_emergencia"] = umbral_emergencia

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, amplitud_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, amplitud_min, hold_max)

    z = ind["zscore"]
    amplitud_ok = ind["amplitud_ok"]
    umbral_emergencia = umbral_z + 1.5

    n = len(z)
    idx = z.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    amp_vals = amplitud_ok.to_numpy()

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        ampi = amp_vals[i]

        if math.isnan(zi) or (not isinstance(ampi, (bool, np.bool_)) and pd.isna(ampi)):
            # datos insuficientes en esta barra: no se puede decidir nada nuevo
            if state != 0:
                bars_held += 1
            continue

        if state == 0:
            # buscar entrada
            if ampi and zi <= -umbral_z:
                entradas_largo[i] = True
                state = 1
                bars_held = 0
            elif ampi and zi >= umbral_z:
                entradas_corto[i] = True
                state = -1
                bars_held = 0
        elif state == 1:
            bars_held += 1
            salir = False
            if abs(zi) <= umbral_salida:
                salir = True
            elif zi <= -umbral_emergencia:
                salir = True
            elif bars_held >= hold_max:
                salir = True
            if salir:
                salidas_largo[i] = True
                state = 0
                bars_held = 0
        elif state == -1:
            bars_held += 1
            salir = False
            if abs(zi) <= umbral_salida:
                salir = True
            elif zi >= umbral_emergencia:
                salir = True
            elif bars_held >= hold_max:
                salir = True
            if salir:
                salidas_corto[i] = True
                state = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
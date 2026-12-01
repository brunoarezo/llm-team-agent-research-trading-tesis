import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "disloc_bars": (1, 10, "int"),
    "hold_max": (5, 60, "int"),
}


def _calcular(df_a, df_b, ventana, disloc_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    ret_a = log_a - log_a.shift(disloc_bars)
    ret_b = log_b - log_b.shift(disloc_bars)
    dislocacion = ret_a - ret_b  # <0: la pata A (audjpy) cayo mas que B (eurjpy)

    return log_a, log_b, spread, media, desv, z, ret_a, ret_b, dislocacion


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, disloc_bars, hold_max):
    log_a, log_b, spread, media, desv, z, ret_a, ret_b, dislocacion = _calcular(
        df_a, df_b, ventana, disloc_bars
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_audjpy"] = log_a
    out["log_eurjpy"] = log_b
    out["spread"] = spread
    out["media_movil"] = media
    out["desv_std"] = desv
    out["z"] = z
    out["ret_audjpy_disloc"] = ret_a
    out["ret_eurjpy_disloc"] = ret_b
    out["dislocacion"] = dislocacion
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, disloc_bars, hold_max):
    _, _, _, _, _, z, _, _, dislocacion = _calcular(df_a, df_b, ventana, disloc_bars)

    idx = df_a.index
    n = len(idx)

    z_vals = z.to_numpy()
    d_vals = dislocacion.to_numpy()

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_en_trade = 0

    for i in range(n):
        zt = z_vals[i]
        dt = d_vals[i]

        if math.isnan(zt):
            continue

        salio_esta_barra = False

        if posicion == 1:
            bars_en_trade += 1
            if abs(zt) <= umbral_salida or bars_en_trade >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                bars_en_trade = 0
                salio_esta_barra = True
        elif posicion == -1:
            bars_en_trade += 1
            if abs(zt) <= umbral_salida or bars_en_trade >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                bars_en_trade = 0
                salio_esta_barra = True

        if posicion == 0 and not salio_esta_barra and not math.isnan(dt):
            if zt < -umbral_entrada and dt < 0.0:
                entradas_largo[i] = True
                posicion = 1
                bars_en_trade = 0
            elif zt > umbral_entrada and dt > 0.0:
                entradas_corto[i] = True
                posicion = -1
                bars_en_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
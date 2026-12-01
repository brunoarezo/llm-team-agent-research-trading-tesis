import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.2, "float"),
    "act_min": (0.5, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, act_min, hold_max):
    """
    Valores continuos intermedios de la estrategia de reversion del spread
    log(sp500) - log(gdaxi) en barras de 4h, con filtro de actividad relativa
    de tics (volumen conjunto vs su media movil).

    df_a = sp500, df_b = gdaxi
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    vol_sum = df_a["volume"] + df_b["volume"]
    vol_media = vol_sum.rolling(window=ventana, min_periods=ventana).mean()
    actividad = vol_sum / vol_media

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
            "vol_sum": vol_sum,
            "vol_media": vol_media,
            "actividad": actividad,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, act_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, act_min, hold_max)

    z = ind["z"]
    actividad = ind["actividad"]

    activo = (actividad > act_min).fillna(False)

    cond_barato = (z < -umbral_z).fillna(False) & activo
    cond_caro = (z > umbral_z).fillna(False) & activo
    cond_cierre_z = (z.abs() < umbral_salida).fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    cond_barato_v = cond_barato.to_numpy()
    cond_caro_v = cond_caro.to_numpy()
    cond_cierre_v = cond_cierre_z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread (compra sp500/vende gdaxi), -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if cond_cierre_v[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_cierre_v[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_barato_v[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro_v[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
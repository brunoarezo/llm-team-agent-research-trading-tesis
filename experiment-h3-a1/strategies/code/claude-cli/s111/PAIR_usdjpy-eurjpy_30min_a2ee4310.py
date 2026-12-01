import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zwin": (20, 200, "int"),
    "zin": (1.0, 3.0, "float"),
    "zout": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _session_mask(index):
    # Sesiones de Londres/Nueva York en UTC: ~07:00 a ~22:00
    hours = index.hour
    return (hours >= 7) & (hours < 22)


def indicators(df_a, df_b, zwin, zin, zout, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=zwin, min_periods=zwin).mean()
    desvio = spread.rolling(window=zwin, min_periods=zwin).std(ddof=0)

    zscore = (spread - media) / desvio.replace(0.0, np.nan)

    sesion_activa = pd.Series(_session_mask(spread.index), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["sesion_activa"] = sesion_activa

    return out


def generate_signals(df_a, df_b, zwin, zin, zout, hold_max):
    ind = indicators(df_a, df_b, zwin, zin, zout, hold_max)
    zscore = ind["zscore"]
    sesion_activa = ind["sesion_activa"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    sesion_vals = sesion_activa.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]
        activa = sesion_vals[i]

        if np.isnan(z):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if not activa:
                continue
            if z < -zin:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > zin:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(z) < zout or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(z) < zout or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
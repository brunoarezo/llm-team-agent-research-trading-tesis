import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_larga": (60, 400, "int"),
    "ventana_corta": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    min_periodos_larga = max(2, ventana_larga // 2)
    deriva = spread.rolling(window=ventana_larga, min_periods=min_periodos_larga).mean()

    resid = spread - deriva

    min_periodos_corta = max(2, ventana_corta // 2)
    desv = resid.rolling(window=ventana_corta, min_periods=min_periodos_corta).std()

    z = resid / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["deriva"] = deriva
    out["resid"] = resid
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_z, hold_max)
    resid = ind["resid"]
    z = ind["z"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    resid_vals = resid.to_numpy()
    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    signo_entrada = 0.0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ri = resid_vals[i]

        if not np.isfinite(zi) or not np.isfinite(ri):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                signo_entrada = -1.0
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                signo_entrada = 1.0
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            signo_actual = math.copysign(1.0, ri) if ri != 0.0 else 0.0
            reversion = (signo_actual != 0.0) and (signo_actual != signo_entrada) and (signo_entrada != 0.0)
            tiempo_agotado = barras_en_pos >= hold_max

            if reversion or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                signo_entrada = 0.0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
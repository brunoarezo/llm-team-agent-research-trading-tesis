import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "banda_salida": (0.05, 0.6, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, banda_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, banda_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, banda_salida, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        z_prev = z_vals[i - 1] if i > 0 else np.nan
        z_curr = z_vals[i]

        if np.isnan(z_curr):
            continue

        if estado == 0:
            # Buscar entrada usando el z-score de la barra ya cerrada (i),
            # la señal se ejecuta en la apertura de la barra siguiente por
            # el motor de backtest; aquí solo marcamos la señal en la barra i.
            if z_curr <= -umbral_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif z_curr >= umbral_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruzo_cero = False
            if not np.isnan(z_prev):
                if estado == 1 and (z_prev < -banda_salida) and (z_curr >= -banda_salida):
                    cruzo_cero = True
                elif estado == -1 and (z_prev > banda_salida) and (z_curr <= banda_salida):
                    cruzo_cero = True
            # también permitir salida directa si ya está dentro de banda
            dentro_banda = abs(z_curr) <= banda_salida

            if cruzo_cero or dentro_banda or barras_en_pos >= hold_max:
                if estado == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "max_barras": (10, 60, "int"),
}

# Sesion de contado de EEUU (asumiendo timestamps en hora local del mercado,
# aprox. 9:30-16:00). No es un parametro libre: es la regla de la idea.
SESSION_START_HOUR = 9
SESSION_END_HOUR = 16


def indicators(df_a, df_b, ventana, umbral_entrada, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    in_session = (hour >= SESSION_START_HOUR) & (hour < SESSION_END_HOUR)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "in_session": in_session,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, max_barras)

    z = ind["zscore"].values
    in_session = ind["in_session"].values
    n = len(z)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z[i]
        if math.isnan(zi):
            continue

        if position == 0:
            if in_session[i]:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_position = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_position = 0
        else:
            bars_in_position += 1
            if position == 1:
                if zi >= 0.0 or bars_in_position >= max_barras:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_position = 0
            elif position == -1:
                if zi <= 0.0 or bars_in_position >= max_barras:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
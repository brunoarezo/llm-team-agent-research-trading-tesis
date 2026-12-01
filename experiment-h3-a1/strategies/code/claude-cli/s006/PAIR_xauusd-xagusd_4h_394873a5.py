import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_sma": (40, 240, "int"),
    "ventana_pendiente": (10, 60, "int"),
    "umbral_pendiente": (0.0, 1.5, "float"),
}


def indicators(df_a, df_b, ventana_sma, ventana_pendiente, umbral_pendiente):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # log-spread entre las dos patas
    s = log_a - log_b

    # media móvil del spread (causal: solo usa barras pasadas y la actual)
    sma_s = s.rolling(window=ventana_sma, min_periods=ventana_sma).mean()

    # pendiente de la media móvil: diferencia hacia atrás sobre 'ventana_pendiente' barras
    slope = sma_s.diff(ventana_pendiente)

    # normalización de la pendiente por su propia volatilidad reciente,
    # para poder exigir un umbral de "pendiente significativa" comparable entre regímenes
    slope_std = slope.rolling(window=ventana_sma, min_periods=ventana_pendiente).std()
    slope_norm = slope / slope_std
    slope_norm = slope_norm.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # condiciones de régimen: spread por encima/por debajo de su media,
    # confirmado por una pendiente de la media con el mismo signo y magnitud suficiente
    cond_long = (s > sma_s) & (slope_norm > umbral_pendiente)
    cond_short = (s < sma_s) & (slope_norm < -umbral_pendiente)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["sma_spread"] = sma_s
    out["slope"] = slope
    out["slope_std"] = slope_std
    out["slope_norm"] = slope_norm
    out["cond_long"] = cond_long.fillna(False)
    out["cond_short"] = cond_short.fillna(False)
    return out


def generate_signals(df_a, df_b, ventana_sma, ventana_pendiente, umbral_pendiente):
    ind = indicators(df_a, df_b, ventana_sma, ventana_pendiente, umbral_pendiente)
    cond_long = ind["cond_long"]
    cond_short = ind["cond_short"]

    # las condiciones son mutuamente excluyentes por construcción
    # (s no puede estar a la vez por encima y por debajo de su propia media),
    # pero se fuerza la exclusividad explícitamente como salvaguarda
    conflicto = cond_long & cond_short
    cond_long = cond_long & ~conflicto
    cond_short = cond_short & ~conflicto

    prev_long = cond_long.shift(1, fill_value=False)
    prev_short = cond_short.shift(1, fill_value=False)

    # entradas solo en el flanco de subida de cada condición (evita reentradas
    # continuas mientras la condición se mantiene activa)
    entradas_largo = cond_long & ~prev_long
    entradas_corto = cond_short & ~prev_short

    # se sale cuando deja de cumplirse la condición de régimen: eso ocurre
    # exactamente cuando el spread cruza su media en sentido contrario
    # o cuando la pendiente cambia de signo/pierde fuerza, lo que ocurra primero
    salidas_largo = ~cond_long
    salidas_corto = ~cond_short

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
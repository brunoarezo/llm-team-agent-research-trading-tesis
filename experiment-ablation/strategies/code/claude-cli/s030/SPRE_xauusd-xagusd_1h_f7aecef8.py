import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (60, 200, "int"),
    "umbral_z": (1.0, 2.5, "float"),
    "horizonte_salida": (15, 60, "int"),
    "umbral_z_stop": (2.5, 5.0, "float"),
    "umbral_corr_min": (0.2, 0.6, "float"),
}

# Sesión de ejecución fija (Londres + Nueva York, hora del servidor).
_HORA_INICIO_SESION = 7
_HORA_FIN_SESION = 21


def indicators(df_a, df_b, ventana, umbral_z, horizonte_salida, umbral_z_stop, umbral_corr_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / sigma

    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()
    corr_movil = ret_a.rolling(window=ventana, min_periods=ventana).corr(ret_b)

    horas = pd.DatetimeIndex(df_a.index).hour
    en_sesion = pd.Series(
        (horas >= _HORA_INICIO_SESION) & (horas < _HORA_FIN_SESION),
        index=df_a.index,
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "sigma_spread": sigma,
            "zscore": zscore,
            "corr_movil": corr_movil,
            "en_sesion": en_sesion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, horizonte_salida, umbral_z_stop, umbral_corr_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, horizonte_salida, umbral_z_stop, umbral_corr_min)

    z = ind["zscore"]
    corr_movil = ind["corr_movil"]
    en_sesion = ind["en_sesion"]

    datos_validos = z.notna() & corr_movil.notna()
    filtro_correlacion = corr_movil > umbral_corr_min
    condicion_entrada = datos_validos & filtro_correlacion & en_sesion

    # Spread barato -> largo spread (comprar A / vender B).
    entradas_largo = condicion_entrada & (z < -umbral_z)
    # Spread caro -> corto spread (vender A / comprar B).
    entradas_corto = condicion_entrada & (z > umbral_z)

    # --- Barras transcurridas desde la última entrada (para la salida por tiempo) ---
    posiciones = pd.Series(np.arange(len(z)), index=z.index)

    idx_ultima_entrada_largo = posiciones.where(entradas_largo).ffill()
    barras_desde_entrada_largo = posiciones - idx_ultima_entrada_largo
    salida_tiempo_largo = barras_desde_entrada_largo >= horizonte_salida

    idx_ultima_entrada_corto = posiciones.where(entradas_corto).ffill()
    barras_desde_entrada_corto = posiciones - idx_ultima_entrada_corto
    salida_tiempo_corto = barras_desde_entrada_corto >= horizonte_salida

    # --- Salida por reversión a cero del z-score ---
    salida_cero_largo = z >= 0
    salida_cero_corto = z <= 0

    # --- Salida por cambio de régimen (stop-loss sobre el z-score) ---
    stop_largo = z <= -umbral_z_stop
    stop_corto = z >= umbral_z_stop

    salidas_largo = (salida_cero_largo | salida_tiempo_largo | stop_largo) & z.notna()
    salidas_corto = (salida_cero_corto | salida_tiempo_corto | stop_corto) & z.notna()

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread oro-plata en desviaciones extremas
#
# Construye el log-ratio r_t = log(close_xauusd) - log(close_xagusd), lo
# normaliza con un z-score frente a su propia media móvil exponencial y
# desviación típica en una ventana `ventana`, y opera la reversión del
# z-score hacia el centro. Se filtra la entrada cuando la volatilidad del
# propio spread está en el percentil alto de los últimos 500 barras
# (repricing estructural, no shock de liquidez transitorio).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (15, 150, "int"),      # ventana de la EMA y la desv. típica del log-ratio
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para abrir el spread
    "z_salida": (0.1, 1.5, "float"),  # umbral de z-score para cerrar hacia el centro
    "max_bars": (5, 60, "int"),       # barras máximas en posición antes de cerrar por tiempo
}

_PCT_WINDOW = 500   # barras usadas para el percentil de volatilidad del spread (fijo, no libre)
_PCT_LEVEL = 0.90    # percentil de filtro (fijo, no libre)
_Z_STOP = 3.5        # stop por divergencia extrema (fijo, no libre)


def indicators(df_a, df_b, ventana, z_entrada, z_salida, max_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    ema = log_ratio.ewm(span=ventana, adjust=False, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    std_safe = std.replace(0.0, np.nan)

    z = (log_ratio - ema) / std_safe

    min_pct_periods = max(ventana * 2, 50)
    std_pct90 = std.rolling(window=_PCT_WINDOW, min_periods=min_pct_periods).quantile(_PCT_LEVEL)
    filtro_ok = std < std_pct90

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["ema"] = ema
    out["std"] = std
    out["z"] = z
    out["std_pct90"] = std_pct90
    out["filtro_ok"] = filtro_ok.fillna(False)
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, max_bars):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, max_bars)
    idx = ind.index
    z = ind["z"].to_numpy()
    filtro_ok = ind["filtro_ok"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # 0 = sin posición, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for t in range(n):
        z_t = z[t]
        if np.isnan(z_t):
            continue

        if estado == 0:
            if filtro_ok[t] and z_t < -z_entrada:
                entradas_largo[t] = True
                estado = 1
                barras_en_pos = 0
            elif filtro_ok[t] and z_t > z_entrada:
                entradas_corto[t] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            cruce_centro = z_t >= -z_salida
            por_tiempo = barras_en_pos >= max_bars
            stop = z_t <= -_Z_STOP
            if cruce_centro or por_tiempo or stop:
                salidas_largo[t] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            cruce_centro = z_t <= z_salida
            por_tiempo = barras_en_pos >= max_bars
            stop = z_t >= _Z_STOP
            if cruce_centro or por_tiempo or stop:
                salidas_corto[t] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
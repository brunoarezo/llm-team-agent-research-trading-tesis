import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (24, 500, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    """Alinea las dos series, construye el log-ratio y su z-score causal."""
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z = (spread - media) / desviacion_segura

    return idx, log_a, log_b, spread, media, desviacion, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    idx, log_a, log_b, spread, media, desviacion, z = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_media"] = media
    out["spread_desviacion"] = desviacion
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    idx, _, _, _, _, _, z = _spread_zscore(df_a, df_b, ventana)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_operacion = 0

    for i in range(n):
        zt = z_vals[i]
        if math.isnan(zt):
            continue

        if estado == 0:
            if zt < -umbral_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_operacion = 0
            elif zt > umbral_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_operacion = 0
        else:
            barras_en_operacion += 1
            az = abs(zt)
            condicion_salida = (
                az < umbral_salida
                or barras_en_operacion >= hold_max
                or az > umbral_stop
            )
            if condicion_salida:
                if estado == 1:
                    salidas_largo[i] = True
                elif estado == -1:
                    salidas_corto[i] = True
                estado = 0
                barras_en_operacion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
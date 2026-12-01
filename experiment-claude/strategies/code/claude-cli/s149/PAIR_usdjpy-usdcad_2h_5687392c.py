import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "quantil_vol": (0.60, 0.95, "float"),
}


def _spread_zscore(df_a, df_b, ventana, quantil_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    # umbral de estabilidad del residuo: cuantil de la propia desv sobre
    # las últimas 500 barras (rolling, sin usar información futura)
    vol_umbral = desv.rolling(500, min_periods=ventana).quantile(quantil_vol)
    residuo_estable = desv <= vol_umbral

    return spread, media, desv, z, vol_umbral, residuo_estable


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, quantil_vol):
    spread, media, desv, z, vol_umbral, residuo_estable = _spread_zscore(
        df_a, df_b, ventana, quantil_vol
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["vol_umbral"] = vol_umbral
    out["residuo_estable"] = residuo_estable
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, quantil_vol):
    spread, media, desv, z, vol_umbral, residuo_estable = _spread_zscore(
        df_a, df_b, ventana, quantil_vol
    )

    valido = z.notna() & residuo_estable

    spread_barato = valido & (z <= -z_entry)
    spread_caro = valido & (z >= z_entry)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    barato_vals = spread_barato.to_numpy()
    caro_vals = spread_caro.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if not np.isnan(zi):
                if barato_vals[i]:
                    entradas_largo_arr[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif caro_vals[i]:
                    entradas_corto_arr[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion = (not np.isnan(zi)) and (abs(zi) <= z_exit)
            tiempo_agotado = barras_en_posicion >= hold_max

            if posicion == 1 and (reversion or tiempo_agotado):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (reversion or tiempo_agotado):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
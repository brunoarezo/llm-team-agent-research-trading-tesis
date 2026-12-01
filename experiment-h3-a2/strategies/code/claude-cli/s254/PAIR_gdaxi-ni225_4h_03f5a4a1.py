import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "ventana_z": (20, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, lookback, ventana_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(lookback))
    log_ret_b = np.log(close_b / close_b.shift(lookback))

    spread = log_ret_a - log_ret_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    return spread, media, desv, zscore


def indicators(df_a, df_b, lookback, ventana_z, umbral_entrada, umbral_salida, hold_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, lookback, ventana_z)

    out = pd.DataFrame(index=df_a.index)
    out["log_ret_a"] = np.log(df_a["close"] / df_a["close"].shift(lookback))
    out["log_ret_b"] = np.log(df_b["close"] / df_b["close"].shift(lookback))
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, lookback, ventana_z, umbral_entrada, umbral_salida, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, lookback, ventana_z)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if z < -umbral_entrada:
                entradas_largo_np[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > umbral_entrada:
                entradas_corto_np[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(z) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo_np[i] = True
                else:
                    salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
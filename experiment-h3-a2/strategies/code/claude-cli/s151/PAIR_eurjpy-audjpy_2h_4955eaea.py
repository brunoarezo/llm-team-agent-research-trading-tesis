import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "min_vol_pct": (0.1, 0.6, "float"),
}


def indicators(df_a, df_b, lookback_n, z_entrada, z_salida, hold_max, min_vol_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=lookback_n, min_periods=lookback_n).mean()
    desv = log_spread.rolling(window=lookback_n, min_periods=lookback_n).std()

    zscore = (log_spread - media) / desv.replace(0, np.nan)

    # Percentil de la desviación actual respecto a sus últimas 500 barras
    # (usando solo datos pasados, ventana expansiva limitada a 500 barras)
    vol_pct_rank = desv.rolling(window=500, min_periods=lookback_n).apply(
        lambda x: (x < x[-1]).sum() / len(x) if len(x) > 0 else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["vol_pct_rank"] = vol_pct_rank

    return out


def generate_signals(df_a, df_b, lookback_n, z_entrada, z_salida, hold_max, min_vol_pct):
    ind = indicators(df_a, df_b, lookback_n, z_entrada, z_salida, hold_max, min_vol_pct)

    zscore = ind["zscore"]
    vol_pct_rank = ind["vol_pct_rank"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = zscore.notna() & vol_pct_rank.notna()
    amplitud_ok = vol_pct_rank >= min_vol_pct

    z_vals = zscore.values
    valid_vals = valid.values
    amplitud_vals = amplitud_ok.values

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            # Sin datos suficientes: si estamos en posición, seguimos contando barras
            if estado != 0:
                barras_en_pos += 1
            continue

        z = z_vals[i]

        if estado == 0:
            if amplitud_vals[i] and z < -z_entrada:
                entradas_largo_arr[i] = True
                estado = 1
                barras_en_pos = 0
            elif amplitud_vals[i] and z > z_entrada:
                entradas_corto_arr[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto
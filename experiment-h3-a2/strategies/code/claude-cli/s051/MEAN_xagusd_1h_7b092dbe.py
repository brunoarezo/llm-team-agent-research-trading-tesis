import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (3, 15, "int"),
    "vol_lookback": (100, 400, "int"),
    "umbral_entrada": (1.5, 3.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "umbral_salida": (0.5, 2.0, "float"),
}


def indicators(df, m, vol_lookback, umbral_entrada, vol_mult, umbral_salida):
    close = df["close"]
    volume = df["volume"]
    low = df["low"]

    # Rentabilidad logaritmica de las ultimas m barras
    log_close = np.log(close)
    r = log_close - log_close.shift(m)

    # Sigma: desviacion tipica de rentabilidades de m barras solapadas,
    # sobre una ventana de vol_lookback barras. Solo usa datos pasados.
    sigma = r.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Confirmacion de volumen: volumen actual vs media movil de 50 barras
    vol_media = volume.rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_media

    # Signo de absorcion: cierre por encima del minimo de la barra actual,
    # expresado como posicion relativa dentro del rango de la barra
    rango = (df["high"] - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    out["umbral_entrada_nivel"] = -umbral_entrada * sigma
    return out


def generate_signals(df, m, vol_lookback, umbral_entrada, vol_mult, umbral_salida):
    ind = indicators(df, m, vol_lookback, umbral_entrada, vol_mult, umbral_salida)
    close = df["close"]
    log_close = np.log(close)

    r = ind["r"]
    sigma = ind["sigma"]
    vol_ratio = ind["vol_ratio"]
    pos_en_rango = ind["pos_en_rango"]

    cond_extension = r < (-umbral_entrada * sigma)
    cond_volumen = vol_ratio > vol_mult
    cond_absorcion = pos_en_rango > 0.0

    entries = (cond_extension & cond_volumen & cond_absorcion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    log_close_arr = log_close.to_numpy()
    sigma_arr = sigma.to_numpy()

    max_hold = 24  # 1 dia en barras de 1h

    for i in entry_idx:
        entry_price_log = log_close_arr[i]
        entry_sigma = sigma_arr[i]
        if np.isnan(entry_sigma):
            continue

        limite = min(i + max_hold, n - 1)
        exit_pos = limite  # por defecto: salida por tiempo

        for j in range(i + 1, limite + 1):
            ret_desde_entrada = log_close_arr[j] - entry_price_log
            if ret_desde_entrada > umbral_salida * entry_sigma:
                exit_pos = j
                break
            if ret_desde_entrada < -1.5 * entry_sigma:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (13, 15, "int"),
    "ventana_horas": (1, 3, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _session_mask(df, hora_ini, ventana_horas):
    hora = df.index.hour
    hora_fin = (hora_ini + ventana_horas) % 24
    if hora_fin > hora_ini:
        return (hora >= hora_ini) & (hora < hora_fin)
    else:
        return (hora >= hora_ini) | (hora < hora_fin)


def indicators(df, hora_ini, ventana_horas, k_sigma, n_vol, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ret_barra = (close - open_) / open_
    vol_ref = ret_barra.rolling(window=n_vol, min_periods=n_vol).std()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    en_ventana = pd.Series(_session_mask(df, hora_ini, ventana_horas), index=df.index)

    umbral_caida = -k_sigma * vol_ref

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["vol_ref"] = vol_ref
    out["umbral_caida"] = umbral_caida
    out["pos_en_rango"] = pos_en_rango
    out["en_ventana"] = en_ventana.astype(float)
    return out


def generate_signals(df, hora_ini, ventana_horas, k_sigma, n_vol, hold_bars):
    ind = indicators(df, hora_ini, ventana_horas, k_sigma, n_vol, hold_bars)

    caida_fuerte = ind["ret_barra"] < ind["umbral_caida"]
    cierre_bajo = ind["pos_en_rango"] < (1.0 / 3.0)
    en_ventana = ind["en_ventana"] > 0.5
    vol_valida = ind["vol_ref"].notna()

    entries = caida_fuerte & cierre_bajo & en_ventana & vol_valida
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(n, dtype=bool)
    for i in idx_pos:
        j = i + hold_bars
        if j < n:
            exit_arr[j] = True
    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits
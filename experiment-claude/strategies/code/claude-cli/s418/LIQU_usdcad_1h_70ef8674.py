import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 5, "int"),
    "ancho_ventana": (2, 6, "int"),
    "k_desplaz": (0.4, 1.5, "float"),
    "n_atr": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_ini, ancho_ventana, k_desplaz, n_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    eps = 1e-9

    rango_barra = high - low
    atr = rango_barra.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    hora = df.index.hour
    hora_ini_mod = hora_ini % 24
    offset = (pd.Series(hora, index=df.index) - hora_ini_mod) % 24
    en_ventana = offset < ancho_ventana

    cuerpo = close - open_
    desplaz_umbral = -k_desplaz * atr

    pos_en_rango = (close - low) / (rango_barra + eps)

    # mediana de volumen de las ultimas 50 barras de esa misma hora
    vol_df = pd.DataFrame({"volume": volume, "hora": hora}, index=df.index)
    vol_mediana_hora = pd.Series(index=df.index, dtype=float)
    for h in range(24):
        mask = vol_df["hora"] == h
        serie_h = vol_df.loc[mask, "volume"]
        mediana_h = serie_h.shift(1).rolling(window=50, min_periods=10).median()
        vol_mediana_hora.loc[mask] = mediana_h

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["en_ventana"] = en_ventana.astype(float)
    out["cuerpo"] = cuerpo
    out["desplaz_umbral"] = desplaz_umbral
    out["pos_en_rango"] = pos_en_rango
    out["vol_mediana_hora"] = vol_mediana_hora
    out["volume"] = volume
    return out


def generate_signals(df, hora_ini, ancho_ventana, k_desplaz, n_atr, hold_bars):
    ind = indicators(df, hora_ini, ancho_ventana, k_desplaz, n_atr, hold_bars)

    open_ = df["open"]
    close = df["close"]

    cond_ventana = ind["en_ventana"] > 0.5
    cond_desplaz_neg = close < open_
    cond_desplaz_mag = ind["cuerpo"] < ind["desplaz_umbral"]
    cond_cuartil_bajo = ind["pos_en_rango"] < 0.35
    cond_vol_no_extremo = ind["volume"] < (ind["vol_mediana_hora"] * 2.0)

    entries_raw = (
        cond_ventana
        & cond_desplaz_neg
        & cond_desplaz_mag
        & cond_cuartil_bajo
        & cond_vol_no_extremo
    )
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_open = np.nan

    entries_arr = entries_raw.values
    open_arr = open_.values
    close_arr = close.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                entry_idx = i
                entry_open = open_arr[i]
        else:
            bars_elapsed = i - entry_idx
            cond_tiempo = bars_elapsed >= hold_bars
            cond_reposicion = close_arr[i] > entry_open
            if cond_tiempo or cond_reposicion:
                exits_out[i] = True
                in_position = False
                entry_idx = -1
                entry_open = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits
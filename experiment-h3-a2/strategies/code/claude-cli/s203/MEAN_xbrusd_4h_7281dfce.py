import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_look": (3, 15, "int"),
    "act_mult": (1.2, 3.0, "float"),
    "rech_min": (0.4, 0.85, "float"),
    "obj_atr": (1.0, 4.0, "float"),
}


def indicators(df, n_atr, n_look, act_mult, rech_min, obj_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    atr = rango.rolling(n_atr, min_periods=n_atr).mean()
    vol_media = volume.rolling(n_atr, min_periods=n_atr).mean()

    min_prev = low.shift(1).rolling(n_look, min_periods=n_look).min()
    empuje = low < min_prev

    actividad_ratio = volume / vol_media
    actividad = actividad_ratio > act_mult

    rango_seguro = rango.replace(0, np.nan)
    rechazo_pos = (close - low) / rango_seguro
    rango_mult = 1.2
    rango_amplio = rango > rango_mult * atr
    rechazo = (rechazo_pos > rech_min) & rango_amplio

    n_tend = 50
    media_tend = close.rolling(n_tend, min_periods=n_tend).mean()
    deriva_alcista = close > media_tend

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["vol_media"] = vol_media
    out["min_prev"] = min_prev
    out["actividad_ratio"] = actividad_ratio
    out["rechazo_pos"] = rechazo_pos
    out["media_tend"] = media_tend
    out["empuje"] = empuje.astype(float)
    out["actividad"] = actividad.astype(float)
    out["rechazo"] = rechazo.astype(float)
    out["deriva_alcista"] = deriva_alcista.astype(float)
    out["obj_atr"] = obj_atr

    return out


def generate_signals(df, n_atr, n_look, act_mult, rech_min, obj_atr):
    ind = indicators(df, n_atr, n_look, act_mult, rech_min, obj_atr)

    close = df["close"]
    low = df["low"]

    señal_barra = (
        ind["empuje"].astype(bool)
        & ind["actividad"].astype(bool)
        & ind["rechazo"].astype(bool)
        & ind["deriva_alcista"].astype(bool)
    )

    entradas = señal_barra.shift(1, fill_value=False)

    stop_atr = 1.5
    hold_max = 20

    n = len(df)
    entries_arr = entradas.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    atr_arr = ind["atr"].to_numpy(dtype=float)

    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    entry_idx = -1
    entry_close = np.nan
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if en_posicion:
            objetivo = entry_close + obj_atr * entry_atr
            corte = entry_low - stop_atr * entry_atr
            barras_transcurridas = i - entry_idx

            tocar_objetivo = close_arr[i] >= objetivo
            tocar_stop = close_arr[i] <= corte
            tiempo_agotado = barras_transcurridas >= hold_max

            if tocar_objetivo or tocar_stop or tiempo_agotado:
                exits_arr[i] = True
                en_posicion = False

        if (not en_posicion) and entries_arr[i]:
            if not np.isnan(atr_arr[i]) and not np.isnan(close_arr[i]):
                en_posicion = True
                entry_idx = i
                entry_close = close_arr[i]
                entry_low = low_arr[i]
                entry_atr = atr_arr[i]
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index).fillna(False)
    exits = pd.Series(exits_arr, index=df.index).fillna(False)

    return entries, exits
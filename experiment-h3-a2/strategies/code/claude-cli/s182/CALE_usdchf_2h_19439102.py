import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_barras": (4, 16, "int"),
    "imp_mult": (0.5, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "hora_corte": (6, 16, "int"),
    "vol_lookback": (10, 40, "int"),
}


def indicators(df, imp_barras, imp_mult, hold_bars, hora_corte, vol_lookback):
    close = df["close"]
    ret_1 = close.pct_change()
    vol = ret_1.rolling(vol_lookback, min_periods=vol_lookback).std()
    ret_impulso = close.pct_change(imp_barras)

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_martes = (dow == 1) & (hour >= hora_corte)

    umbral_impulso = imp_mult * vol
    senal_impulso = (ret_impulso < 0) & (ret_impulso.abs() > umbral_impulso)

    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret_1
    out["vol"] = vol
    out["ret_impulso"] = ret_impulso
    out["umbral_impulso"] = umbral_impulso
    out["es_martes"] = es_martes.astype(float)
    out["senal_impulso"] = senal_impulso.astype(float)
    return out


def generate_signals(df, imp_barras, imp_mult, hold_bars, hora_corte, vol_lookback):
    ind = indicators(df, imp_barras, imp_mult, hold_bars, hora_corte, vol_lookback)

    close = df["close"]
    n = len(df)

    disparo = ind["es_martes"].astype(bool) & ind["senal_impulso"].astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(disparo.values)[0]
    vol_arr = ind["vol"].values
    close_arr = close.values

    last_exit_pos = -1
    for pos in entry_positions:
        entry_bar = pos + 1
        if entry_bar >= n:
            continue
        # evita solapar posiciones: solo se abre una nueva si la anterior ya cerró
        if entry_bar <= last_exit_pos:
            continue

        entries.iloc[entry_bar] = True

        umbral_salida = vol_arr[pos]
        if np.isnan(umbral_salida):
            umbral_salida = 0.0
        umbral_salida = imp_mult * umbral_salida

        precio_entrada = close_arr[entry_bar]
        exit_bar_forzado = min(entry_bar + hold_bars, n - 1)

        exit_bar = exit_bar_forzado
        for j in range(entry_bar + 1, exit_bar_forzado + 1):
            ret_desde_entrada = (close_arr[j] - precio_entrada) / precio_entrada
            if ret_desde_entrada > umbral_salida:
                exit_bar = j
                break

        exits.iloc[exit_bar] = True
        last_exit_pos = exit_bar

    return entries, exits
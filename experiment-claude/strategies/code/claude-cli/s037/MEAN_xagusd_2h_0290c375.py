import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_lb": (20, 120, "int"),
    "pct_rango": (0.55, 0.95, "float"),
    "k_vol": (0.5, 1.2, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_lb, pct_rango, k_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    true_range = high - low

    rango_percentil = true_range.rolling(n_lb, min_periods=n_lb).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    denom = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / denom

    vol_media = volume.rolling(n_lb, min_periods=n_lb).mean()
    ratio_volumen = volume / vol_media

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["rango_percentil"] = rango_percentil
    out["posicion_cierre"] = posicion_cierre
    out["vol_media"] = vol_media
    out["ratio_volumen"] = ratio_volumen
    return out


def generate_signals(df, n_lb, pct_rango, k_vol, hold_bars):
    ind = indicators(df, n_lb, pct_rango, k_vol, hold_bars)

    rango_prev = ind["rango_percentil"].shift(1)
    posicion_prev = ind["posicion_cierre"].shift(1)
    ratio_vol_prev = ind["ratio_volumen"].shift(1)
    high_signal = df["high"].shift(1)

    cond_rango_extremo = rango_prev >= pct_rango
    cond_cierre_bajista = posicion_prev <= 0.25
    cond_participacion_baja = ratio_vol_prev < k_vol

    entries = cond_rango_extremo & cond_cierre_bajista & cond_participacion_baja
    entries = entries.fillna(False)

    exit_por_precio = df["close"] > high_signal
    exit_por_precio = exit_por_precio.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    exit_precio_arr = exit_por_precio.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if exit_precio_arr[i] or barras_en_posicion >= hold_bars:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
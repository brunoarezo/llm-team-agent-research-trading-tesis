import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_ratio": (40, 400, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, lookback_ratio, z_entry, z_exit, hold_max):
    ratio = df_a["close"] / df_b["close"]
    m = ratio.rolling(window=lookback_ratio, min_periods=lookback_ratio).mean()
    s = ratio.rolling(window=lookback_ratio, min_periods=lookback_ratio).std()

    z = (ratio - m) / s

    upper_band = m + z_entry * s
    lower_band = m - z_entry * s
    upper_exit = m + z_exit * s
    lower_exit = m - z_exit * s

    ratio_prev = ratio.shift(1)
    m_prev = m.shift(1)
    s_prev = s.shift(1)
    lower_band_prev = lower_band.shift(1)
    upper_band_prev = upper_band.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mean"] = m
    out["std"] = s
    out["zscore"] = z
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["upper_exit"] = upper_exit
    out["lower_exit"] = lower_exit
    out["ratio_prev"] = ratio_prev
    out["mean_prev"] = m_prev
    out["std_prev"] = s_prev
    out["lower_band_prev"] = lower_band_prev
    out["upper_band_prev"] = upper_band_prev
    out["dist_to_mean"] = (ratio - m).abs()

    return out


def generate_signals(df_a, df_b, lookback_ratio, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback_ratio, z_entry, z_exit, hold_max)

    ratio = ind["ratio"]
    ratio_prev = ind["ratio_prev"]
    m = ind["mean"]
    s = ind["std"]
    lower_band_prev = ind["lower_band_prev"]
    upper_band_prev = ind["upper_band_prev"]

    valid = m.notna() & s.notna() & (s > 0) & ratio_prev.notna() & lower_band_prev.notna() & upper_band_prev.notna()

    # Barra previa cerrada por debajo de la banda inferior, y la barra actual
    # (ya cerrada) revirtió al alza respecto a la anterior -> spread barato,
    # se entra largo el spread (comprar A / vender B).
    cond_cheap_prev = (ratio_prev < lower_band_prev) & valid
    reverted_up = ratio > ratio_prev
    entries_long = cond_cheap_prev & reverted_up

    # Barra previa cerrada por encima de la banda superior, y la barra actual
    # revirtió a la baja -> spread caro, se entra corto el spread.
    cond_expensive_prev = (ratio_prev > upper_band_prev) & valid
    reverted_down = ratio < ratio_prev
    entries_short = cond_expensive_prev & reverted_down

    # Exclusividad mutua (no deberían solaparse por construcción, pero se
    # fuerza por seguridad).
    overlap = entries_long & entries_short
    entries_long = entries_long & ~overlap
    entries_short = entries_short & ~overlap

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)

    # Salida por retorno a la banda interior (|ratio - m| < z_exit*s)
    inner_band = (ratio - m).abs() < (z_exit * s)
    inner_band = inner_band.fillna(False)

    # Salida por tiempo máximo en posición: se calcula por separado para
    # cada lado usando un contador de barras desde la última entrada,
    # sin mirar al futuro (solo información pasada/actual).
    n = len(ratio)
    exits_long = pd.Series(False, index=ratio.index)
    exits_short = pd.Series(False, index=ratio.index)

    in_long = False
    bars_in_long = 0
    in_short = False
    bars_in_short = 0

    entries_long_arr = entries_long.values
    entries_short_arr = entries_short.values
    inner_band_arr = inner_band.values
    exits_long_arr = exits_long.values.copy()
    exits_short_arr = exits_short.values.copy()

    for i in range(n):
        # Gestión de posición larga del spread
        if in_long:
            bars_in_long += 1
            time_out = bars_in_long >= hold_max
            band_out = inner_band_arr[i]
            if time_out or band_out:
                exits_long_arr[i] = True
                in_long = False
                bars_in_long = 0

        if entries_long_arr[i] and not in_long:
            in_long = True
            bars_in_long = 0

        # Gestión de posición corta del spread
        if in_short:
            bars_in_short += 1
            time_out = bars_in_short >= hold_max
            band_out = inner_band_arr[i]
            if time_out or band_out:
                exits_short_arr[i] = True
                in_short = False
                bars_in_short = 0

        if entries_short_arr[i] and not in_short:
            in_short = True
            bars_in_short = 0

    exits_long = pd.Series(exits_long_arr, index=ratio.index)
    exits_short = pd.Series(exits_short_arr, index=ratio.index)

    return entries_long, exits_long, entries_short, exits_short
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "breakout_n": (8, 70, "int"),
    "activity_win": (4, 30, "int"),
    "vol_mult": (0.8, 2.0, "float"),
    "exit_n": (4, 25, "int"),
    "max_hold": (12, 130, "int"),
}


def indicators(df, breakout_n, activity_win, vol_mult, exit_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de Donchian superior calculado SOLO con barras previas (shift(1))
    donchian_upper = high.shift(1).rolling(window=breakout_n, min_periods=breakout_n).max()
    # Canal de salida (inferior), también con barras previas
    donchian_lower_exit = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # Régimen de actividad: mediana de volumen reciente vs mediana de volumen base,
    # ambas medidas sobre barras estrictamente anteriores a la barra actual (shift(1))
    vol_prev = volume.shift(1)
    recent_median_vol = vol_prev.rolling(window=activity_win, min_periods=activity_win).median()
    base_median_vol = vol_prev.shift(activity_win).rolling(
        window=3 * activity_win, min_periods=3 * activity_win
    ).median()

    activity_ratio = recent_median_vol / base_median_vol.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_exit"] = donchian_lower_exit
    out["recent_median_vol"] = recent_median_vol
    out["base_median_vol"] = base_median_vol
    out["activity_ratio"] = activity_ratio
    out["vol_mult_threshold"] = vol_mult
    out["close"] = close
    return out


def generate_signals(df, breakout_n, activity_win, vol_mult, exit_n, max_hold):
    ind = indicators(df, breakout_n, activity_win, vol_mult, exit_n, max_hold)

    close = df["close"]

    breakout_cond = close > ind["donchian_upper"]
    activity_cond = ind["activity_ratio"] > vol_mult

    raw_entry = (breakout_cond & activity_cond).fillna(False)

    # Entrada en la apertura de t+1: desplazamos la señal una barra hacia adelante
    entries = raw_entry.shift(1).fillna(False)
    entries = entries.astype(bool)

    exit_channel = close < ind["donchian_lower_exit"]
    exit_channel = exit_channel.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_channel_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
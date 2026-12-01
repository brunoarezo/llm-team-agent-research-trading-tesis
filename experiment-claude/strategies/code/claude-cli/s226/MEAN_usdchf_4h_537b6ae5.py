import pandas as pd
import numpy as np

PARAM_SPACE = {
    "banda_n": (10, 60, "int"),
    "k_abajo": (0.5, 2.5, "float"),
    "k_vol": (0.5, 2.5, "float"),
    "hold_max": (5, 60, "int"),
    "stop_sigma": (0.5, 3.0, "float"),
}


def indicators(df, banda_n, k_abajo, k_vol, hold_max, stop_sigma):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(banda_n, min_periods=banda_n).mean()
    std = close.rolling(banda_n, min_periods=banda_n).std()

    # La banda se calcula con datos hasta la barra ANTERIOR: si se usara la
    # media/desviacion de la propia barra que hace el extremo, ese mismo
    # movimiento infla la desviacion y el umbral se vuelve inalcanzable
    # (el precio "persigue" a la banda y la señal nunca dispara).
    sma_prev = sma.shift(1)
    std_prev = std.shift(1)
    lower_band = sma_prev - k_abajo * std_prev

    vol_avg20 = volume.rolling(20, min_periods=20).mean().shift(1)
    vol_ratio = volume / vol_avg20

    low_prev = low.shift(1)
    exhaustion = low - low_prev  # > 0 => la barra dejo de extender el minimo

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["vol_avg20"] = vol_avg20
    out["vol_ratio"] = vol_ratio
    out["exhaustion"] = exhaustion
    out["dist_to_band"] = close - lower_band
    return out


def generate_signals(df, banda_n, k_abajo, k_vol, hold_max, stop_sigma):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, banda_n, k_abajo, k_vol, hold_max, stop_sigma)
    sma = ind["sma"]
    std = ind["std"]
    lower_band = ind["lower_band"]
    vol_ratio = ind["vol_ratio"]

    low_prev = low.shift(1)
    stopped_falling = low > low_prev  # barra de agotamiento, no de extension

    entry_raw = (
        (close < lower_band)
        & stopped_falling
        & (vol_ratio > k_vol)
        & lower_band.notna()
        & vol_ratio.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_vals = sma.values
    std_vals = std.values
    entry_raw_vals = entry_raw.values

    in_position = False
    entry_price = np.nan
    entry_std = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_vals[i]
            target = sma_vals[i]
            stop_level = entry_price - stop_sigma * entry_std

            hit_target = (not np.isnan(target)) and price >= target
            hit_stop = (not np.isnan(stop_level)) and price <= stop_level
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_std = np.nan
                bars_in_trade = 0
        else:
            if entry_raw_vals[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_std = std_vals[i] if not np.isnan(std_vals[i]) else 0.0
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
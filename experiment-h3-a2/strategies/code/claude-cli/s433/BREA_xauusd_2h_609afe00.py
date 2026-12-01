import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "channel_len": (20, 100, "int"),
    "part_mult": (0.7, 2.5, "float"),
    "trend_ma": (50, 220, "int"),
    "exit_len": (8, 40, "int"),
    "max_hold": (20, 100, "int"),
}


def indicators(df, channel_len, part_mult, trend_ma, exit_len, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo del rango previo (excluye la barra actual)
    donchian_high = high.shift(1).rolling(channel_len).max()
    # Mínimo del canal de salida (excluye la barra actual)
    donchian_low_exit = low.shift(1).rolling(exit_len).min()

    # Mediana de volumen del mismo rango previo (excluye la barra actual)
    vol_median = volume.shift(1).rolling(channel_len).median()
    vol_ratio = volume / vol_median

    # Tendencia de fondo
    sma_trend = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["sma_trend"] = sma_trend
    out["part_mult_threshold"] = part_mult
    out["max_hold"] = max_hold
    return out


def generate_signals(df, channel_len, part_mult, trend_ma, exit_len, max_hold):
    close = df["close"]
    ind = indicators(df, channel_len, part_mult, trend_ma, exit_len, max_hold)

    breakout = close > ind["donchian_high"]
    participation_ok = ind["vol_ratio"] > part_mult
    trend_ok = close > ind["sma_trend"]

    raw_entry = breakout & participation_ok & trend_ok
    raw_entry = raw_entry.fillna(False)

    # Entrada efectiva en la apertura de la barra siguiente:
    # la señal calculada en t se ejecuta en t+1, así que la desplazamos
    # un paso hacia adelante para marcar la barra en la que realmente se opera.
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf

    exit_low = ind["donchian_low_exit"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()

    for i in range(n):
        if in_position:
            if close_vals[i] > highest_since_entry:
                highest_since_entry = close_vals[i]

            hit_exit_channel = (
                not math.isnan(exit_low[i]) and close_vals[i] < exit_low[i]
            )

            bars_held = i - entry_idx
            dead_trade = bars_held >= max_hold and close_vals[i] <= highest_since_entry

            if hit_exit_channel or dead_trade:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            highest_since_entry = close_vals[i]

    return entries, exits
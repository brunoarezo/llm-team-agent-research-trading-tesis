import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 50, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "salida_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
    "vol_sma_n": (10, 40, "int"),
}


def indicators(df, donchian_n, vol_mult, salida_n, hold_max, vol_sma_n):
    close = df["close"]
    volume = df["volume"]

    # Máximo de los cierres de las donchian_n barras ANTERIORES (excluye la actual)
    donchian_high = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    # Mínimo de los cierres de las salida_n barras ANTERIORES (excluye la actual)
    donchian_low_exit = close.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    # SMA de volumen calculada sobre las barras ANTERIORES (excluye la actual)
    vol_sma = volume.shift(1).rolling(window=vol_sma_n, min_periods=vol_sma_n).mean()
    vol_threshold = vol_sma * vol_mult

    out = pd.DataFrame(
        {
            "close": close,
            "volume": volume,
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "vol_sma": vol_sma,
            "vol_threshold": vol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, vol_mult, salida_n, hold_max, vol_sma_n):
    ind = indicators(df, donchian_n, vol_mult, salida_n, hold_max, vol_sma_n)

    close = df["close"]
    volume = df["volume"]

    # Señal cruda de ruptura con participación creciente (sin gestión de estado todavía)
    raw_entry = (close > ind["donchian_high"]) & (volume > ind["vol_threshold"])
    raw_entry = raw_entry.fillna(False)

    # Señal cruda de ruptura bajista del canal de salida
    raw_exit = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits
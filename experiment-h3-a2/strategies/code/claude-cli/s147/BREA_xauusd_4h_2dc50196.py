import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "vol_n": (5, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, don_n, vol_n, vol_mult, exit_n):
    # Máximo de los don_n máximos previos, excluyendo la barra actual.
    donchian_high = df["high"].shift(1).rolling(window=don_n, min_periods=don_n).max()

    # Volumen medio de las vol_n barras previas, excluyendo la barra actual.
    avg_volume = df["volume"].shift(1).rolling(window=vol_n, min_periods=vol_n).mean()

    # Razón entre el volumen de la barra que cierra y su media previa.
    vol_ratio = df["volume"] / avg_volume

    # Mínimo de las exit_n barras previas, excluyendo la barra actual (canal opuesto para salida).
    donchian_low_exit = df["low"].shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "avg_volume": avg_volume,
            "vol_ratio": vol_ratio,
            "donchian_low_exit": donchian_low_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, vol_n, vol_mult, exit_n):
    ind = indicators(df, don_n, vol_n, vol_mult, exit_n)

    max_hold = 120

    breakout = df["close"] > ind["donchian_high"]
    vol_ok = df["volume"] > (vol_mult * ind["avg_volume"])
    raw_entries = (breakout & vol_ok).fillna(False).to_numpy()

    raw_exit_signal = (df["close"] < ind["donchian_low_exit"]).fillna(False).to_numpy()

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entries[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_signal[i] or bars_held >= max_hold:
                exits_out[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits
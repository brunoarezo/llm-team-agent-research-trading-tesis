import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "struct_window": (10, 30, "int"),
    "confirm_window": (5, 12, "int"),
    "exit_window": (4, 10, "int"),
    "vol_mult": (0.8, 1.5, "float"),
}


def indicators(df, struct_window, confirm_window, exit_window, vol_mult):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Suelo estructural actual: mínimo de las últimas struct_window barras cerradas (excluye la actual)
    swing_low_t = low.shift(1).rolling(struct_window).min()
    # Suelo estructural del tramo anterior, sin solape de ventanas
    swing_low_prev = swing_low_t.shift(struct_window)

    # Techo reciente a romper: máximo de high en las confirm_window barras previas (excluye la actual)
    recent_high = high.shift(1).rolling(confirm_window).max()

    # Volumen medio de referencia sobre las struct_window barras previas (excluye la actual)
    avg_volume = volume.shift(1).rolling(struct_window).mean()

    # Suelo de salida: mínimo de low en las exit_window barras previas (excluye la actual)
    exit_floor = low.shift(1).rolling(exit_window).min()

    out = pd.DataFrame(index=df.index)
    out["swing_low_t"] = swing_low_t
    out["swing_low_prev"] = swing_low_prev
    out["rising_lows"] = swing_low_t - swing_low_prev
    out["recent_high"] = recent_high
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume / avg_volume
    out["exit_floor"] = exit_floor
    out["close"] = close
    return out


def generate_signals(df, struct_window, confirm_window, exit_window, vol_mult):
    ind = indicators(df, struct_window, confirm_window, exit_window, vol_mult)

    rising_structure = ind["swing_low_t"] > ind["swing_low_prev"]
    breakout = df["close"] > ind["recent_high"]
    volume_confirm = df["volume"] > (vol_mult * ind["avg_volume"])

    entries = rising_structure & breakout & volume_confirm
    entries = entries.fillna(False)

    exits = df["close"] < ind["exit_floor"]
    exits = exits.fillna(False)

    return entries, exits
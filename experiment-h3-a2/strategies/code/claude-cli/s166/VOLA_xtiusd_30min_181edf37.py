import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tick_mult": (1.2, 4.0, "float"),
    "tick_n": (5, 40, "int"),
    "look_n": (5, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, tick_mult, tick_n, look_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo, 1 = máximo).
    close_pos = (close - low) / bar_range.replace(0.0, np.nan)
    close_pos = close_pos.fillna(0.0)

    # Media móvil del volumen de tics calculada SOLO con barras anteriores
    # (shift(1) excluye la barra actual, evitando cualquier fuga de información).
    tick_ma = volume.rolling(tick_n, min_periods=tick_n).mean().shift(1)
    tick_ratio = volume / tick_ma

    # Máximo de las `look_n` barras previas (excluye la barra actual).
    prior_high = high.rolling(look_n, min_periods=look_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    out["tick_ma"] = tick_ma
    out["tick_ratio"] = tick_ratio
    out["prior_high"] = prior_high
    return out


def generate_signals(df, tick_mult, tick_n, look_n, hold_max):
    ind = indicators(df, tick_mult, tick_n, look_n, hold_max)

    close = df["close"]
    low = df["low"].to_numpy()

    # Condición cruda de entrada: expansión de tics + cierre en el tercio
    # superior del rango + ruptura del máximo de las `look_n` barras previas.
    raw_entry = (
        (ind["tick_ratio"] > tick_mult)
        & (ind["close_pos"] > 0.66)
        & (close > ind["prior_high"])
    ).to_numpy()

    close_arr = close.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            # Salida por rotura del mínimo de la barra de entrada o por
            # cumplirse el número máximo de barras en la posición.
            if close_arr[i] < entry_low or bars_held >= hold_max:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_low = low[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "nr_bars": (5, 30, "int"),
    "q_contract": (0.3, 0.9, "float"),
    "last_n": (10, 60, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, nr_bars, q_contract, last_n, hold_max):
    high = df["high"]
    low = df["low"]
    bar_range = high - low

    # Ventana de nr_bars barras PREVIAS a la barra actual (excluye la barra
    # en curso, evitando la autorreferencia que impedía cualquier ruptura).
    prior_high_max = high.rolling(nr_bars).max().shift(1)
    prior_low_min = low.rolling(nr_bars).min().shift(1)
    contraction_range = prior_high_max - prior_low_min

    # Rango medio de las last_n barras anteriores a esa ventana de contracción.
    avg_range_prev = bar_range.rolling(last_n).mean().shift(1 + nr_bars)

    contraction_active = (contraction_range < q_contract * avg_range_prev).astype(float)

    # Canal de salida (trailing), también basado solo en barras previas.
    trailing_low = low.rolling(nr_bars).min().shift(1)

    out = pd.DataFrame(
        {
            "prior_high_max": prior_high_max,
            "prior_low_min": prior_low_min,
            "contraction_range": contraction_range,
            "avg_range_prev": avg_range_prev,
            "contraction_active": contraction_active,
            "trailing_low": trailing_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, nr_bars, q_contract, last_n, hold_max):
    ind = indicators(df, nr_bars, q_contract, last_n, hold_max)
    close = df["close"]

    contraction_active = ind["contraction_active"] == 1.0
    breakout = contraction_active & (close > ind["prior_high_max"])

    breakout_vals = breakout.to_numpy()
    close_vals = close.to_numpy()
    trailing_low_vals = ind["trailing_low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            tl = trailing_low_vals[i]
            exit_channel = (not np.isnan(tl)) and (close_vals[i] < tl)
            exit_time = bars_held >= hold_max
            if exit_channel or exit_time:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

        if (not in_position) and breakout_vals[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (40, 400, "int"),
    "entry_q": (0.60, 0.99, "float"),
    "exit_q": (0.20, 0.70, "float"),
    "max_hold": (40, 500, "int"),
}


def indicators(df, n_range, entry_q, exit_q, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de las n_range barras que terminan en la barra actual
    # (no usa información futura: rolling() solo mira hacia atrás).
    roll_high = high.rolling(window=n_range, min_periods=n_range).max()
    roll_low = low.rolling(window=n_range, min_periods=n_range).min()

    range_width = roll_high - roll_low
    # Posición ordinal del cierre dentro de su propio canal, en [0, 1]
    pos = (close - roll_low) / range_width.replace(0, np.nan)

    # Techo del canal hace n_range barras (comparación puramente pasada)
    roll_high_prev = roll_high.shift(n_range)
    channel_rising = roll_high >= roll_high_prev

    out = pd.DataFrame(index=df.index)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["pos"] = pos
    out["roll_high_prev"] = roll_high_prev
    out["channel_rising"] = channel_rising.astype(float)
    return out


def generate_signals(df, n_range, entry_q, exit_q, max_hold):
    ind = indicators(df, n_range, entry_q, exit_q, max_hold)
    pos = ind["pos"]
    channel_rising = ind["channel_rising"].fillna(0).astype(bool)

    raw_entry_cond = (pos >= entry_q) & channel_rising & pos.notna()
    raw_exit_cond = (pos <= exit_q) & pos.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry_cond.to_numpy()
    raw_exit_arr = raw_exit_cond.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_arr[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
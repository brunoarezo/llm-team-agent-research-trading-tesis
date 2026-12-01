import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_anchor": (10, 150, "int"),
    "k_pos": (0.3, 0.9, "float"),
    "hold_mult": (1, 6, "int"),
    "m_trail": (1, 10, "int"),
}


def indicators(df, w_anchor, k_pos, hold_mult, m_trail):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    pos_in_range = (close - low) / rng.replace(0.0, np.nan)

    anchor_mean = close.rolling(window=w_anchor, min_periods=w_anchor).mean()

    # minimo de los low de las ultimas m_trail barras, SIN incluir la barra actual
    trail_min = low.shift(1).rolling(window=m_trail, min_periods=m_trail).min()

    max_hold = pd.Series(float(hold_mult * m_trail), index=df.index)

    out = pd.DataFrame(
        {
            "pos_in_range": pos_in_range,
            "anchor_mean": anchor_mean,
            "trail_min": trail_min,
            "max_hold_bars": max_hold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_anchor, k_pos, hold_mult, m_trail):
    ind = indicators(df, w_anchor, k_pos, hold_mult, m_trail)

    close = df["close"].values
    pos_in_range = ind["pos_in_range"].values
    anchor_mean = ind["anchor_mean"].values
    trail_min = ind["trail_min"].values

    hours = df.index.hour

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    max_hold_bars = hold_mult * m_trail

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        hour = hours[i]

        if not in_position:
            if (
                hour == 16
                and not np.isnan(pos_in_range[i])
                and not np.isnan(anchor_mean[i])
                and pos_in_range[i] >= k_pos
                and close[i] > anchor_mean[i]
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
            continue

        # en posicion
        if pending_exit:
            exits[i] = True
            in_position = False
            entry_idx = -1
            pending_exit = False
            continue

        bars_held = i - entry_idx
        trail_triggered = (not np.isnan(trail_min[i])) and (close[i] < trail_min[i])
        hold_triggered = bars_held >= max_hold_bars

        if trail_triggered or hold_triggered:
            if hour == 0:
                pending_exit = True
            else:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
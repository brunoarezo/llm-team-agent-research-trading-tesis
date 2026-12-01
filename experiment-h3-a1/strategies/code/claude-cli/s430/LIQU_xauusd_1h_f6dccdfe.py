import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "look_bars": (2, 8, "int"),
    "hold_bars": (2, 10, "int"),
    "atr_len": (10, 100, "int"),
}


def indicators(df, drop_atr, look_bars, hold_bars, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    # Máximo de cierre de las 'look_bars' barras PREVIAS (excluye la barra actual)
    ref_max = close.shift(1).rolling(look_bars).max()

    drop = (ref_max - close) / atr

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range  # posición del cierre dentro del rango h-l

    hour = df.index.hour
    in_window = ((hour >= 22) | (hour < 6)).astype(float)
    hour_series = pd.Series(hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ref_max": ref_max,
            "drop": drop,
            "close_pos": close_pos,
            "in_window": in_window,
            "hour": hour_series,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_atr, look_bars, hold_bars, atr_len):
    ind = indicators(df, drop_atr, look_bars, hold_bars, atr_len)
    close = df["close"]

    raw_entry = (
        (ind["in_window"] > 0.5)
        & ind["drop"].notna()
        & (ind["drop"] >= drop_atr)
        & ind["close_pos"].notna()
        & (ind["close_pos"] <= (1.0 / 3.0))
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    hour_vals = ind["hour"].to_numpy()
    ref_max_vals = ind["ref_max"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    hold_counter = 0
    entry_ref_max = np.nan

    for i in range(n):
        if in_position:
            hold_counter += 1
            force_exit = hour_vals[i] >= 8.0
            revert_exit = (
                not math.isnan(entry_ref_max) and close_vals[i] >= entry_ref_max
            )
            time_exit = hold_counter >= hold_bars

            if force_exit or revert_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_ref_max = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                hold_counter = 0
                entry_ref_max = ref_max_vals[i]

    return entries, exits
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "j": (3, 20, "int"),
    "N": (40, 140, "int"),
    "hold_max": (3, 15, "int"),
}


def _techo(df, j, N):
    high_close_mean = df["close"].rolling(window=N, min_periods=N).apply(
        lambda s: np.sort(s.values)[-j:].mean(), raw=True
    )
    return high_close_mean.shift(1)


def indicators(df, j, N, hold_max):
    close = df["close"]

    techo = _techo(df, j, N)

    hora = df.index.hour if hasattr(df.index, "hour") else pd.Series(0, index=df.index)
    operable = pd.Series(hora, index=df.index) != 0

    media24 = close.shift(1).rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["techo"] = techo
    out["close"] = close
    out["media24"] = media24
    out["operable"] = operable.astype(float)
    out["sobre_techo"] = (close > techo).astype(float)
    return out


def generate_signals(df, j, N, hold_max):
    close = df["close"]
    n = len(df)

    techo = _techo(df, j, N)
    sobre = close > techo
    sobre_prev = sobre.shift(1)

    hora = df.index.hour if hasattr(df.index, "hour") else pd.Series(0, index=df.index)
    operable = pd.Series(np.asarray(hora), index=df.index) != 0

    media24 = close.shift(1).rolling(window=24, min_periods=24).mean()

    cond_cruce = sobre & (~sobre_prev.fillna(False)) & sobre.notna() & sobre_prev.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    media24_vals = media24.values
    operable_vals = operable.values
    cond_cruce_vals = cond_cruce.values

    in_position = False
    entry_idx = -1
    pending_exit = False

    for t in range(n):
        if not in_position:
            if cond_cruce_vals[t] and operable_vals[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
                pending_exit = False
        else:
            bars_held = t - entry_idx
            cond_hold = bars_held >= hold_max
            cond_media = (
                not np.isnan(media24_vals[t]) and close_vals[t] < media24_vals[t]
            )

            if pending_exit:
                if operable_vals[t]:
                    exits.iloc[t] = True
                    in_position = False
                    pending_exit = False
                continue

            if cond_hold or cond_media:
                if operable_vals[t]:
                    exits.iloc[t] = True
                    in_position = False
                else:
                    pending_exit = True

    return entries, exits
import pandas as pd
import numpy as np
import math


PARAM_SPACE = {
    "m": (10, 50, "int"),
    "d": (0.5, 3.5, "float"),
    "s": (0.5, 3.0, "float"),
    "h": (5, 28, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _atr(df, period=14):
    tr = _true_range(df)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, m, d, s, h):
    close = df["close"]

    atr0 = _atr(df, 14)
    # Repisa: maximo de los cierres de las m barras ANTERIORES (t-m .. t-1),
    # nunca incluye la barra actual -> shift(1) tras el rolling max.
    S = close.rolling(window=m, min_periods=m).max().shift(1)

    threshold = S - d * atr0
    stop_distance = s * atr0

    out = pd.DataFrame(
        {
            "S": S,
            "atr": atr0,
            "entry_threshold": threshold,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, d, s, h):
    close = df["close"]
    n = len(df)

    atr0 = _atr(df, 14)
    S = close.rolling(window=m, min_periods=m).max().shift(1)

    hour = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_hold_bars = min(int(h), 28)

    in_pos = False
    entry_idx = None
    S_entry = None
    atr_entry = None
    stop_level = None
    target_level = None
    pending_exit = False

    close_vals = close.values
    S_vals = S.values
    atr_vals = atr0.values

    for i in range(n):
        if not in_pos:
            s_i = S_vals[i]
            a_i = atr_vals[i]
            if pd.notna(s_i) and pd.notna(a_i) and hour[i] != 0:
                c_i = close_vals[i]
                if c_i <= s_i - d * a_i:
                    entries.iloc[i] = True
                    in_pos = True
                    entry_idx = i
                    S_entry = s_i
                    atr_entry = a_i
                    stop_level = c_i - s * atr_entry
                    target_level = S_entry
                    pending_exit = False
        else:
            if i > entry_idx:
                bars_held = i - entry_idx
                c_i = close_vals[i]

                if pending_exit:
                    do_exit = True
                else:
                    hit_target = c_i >= target_level
                    hit_stop = c_i <= stop_level
                    hit_hold = bars_held >= max_hold_bars
                    do_exit = hit_target or hit_stop or hit_hold

                if do_exit:
                    if hour[i] == 0:
                        # Regla de la barra de medianoche: se posterga al
                        # cierre de la siguiente barra operable.
                        pending_exit = True
                    else:
                        exits.iloc[i] = True
                        in_pos = False
                        pending_exit = False
                        entry_idx = None
                        S_entry = None
                        atr_entry = None
                        stop_level = None
                        target_level = None

    return entries, exits
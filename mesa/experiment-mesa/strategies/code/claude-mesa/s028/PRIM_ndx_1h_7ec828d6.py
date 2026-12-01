import numpy as np
import pandas as pd

PARAM_SPACE = {
    "g": (0.15, 0.90, "float"),   # mecha_inf minima exigida, en multiplos de ATR
    "f": (0.35, 0.85, "float"),   # fraccion del rango de la barra que debe recuperar el cierre
    "k": (2, 8, "int"),           # ventana de barras previas del bloque europeo
}

_ATR_PERIOD = 100
_HOLD_BARS = 3
_DECISION_HOUR = 19
_FORCED_EXIT_HOUR = 23


def indicators(df, g, f, k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR = media del true range de las ATR_PERIOD barras ANTERIORES (sin la actual)
    atr = true_range.rolling(_ATR_PERIOD).mean().shift(1)

    wick_inf = np.minimum(open_, close) - low

    # minimo y mecha maxima de las k barras inmediatamente anteriores (excluye la actual)
    low_min_prev_k = low.shift(1).rolling(k).min()
    wick_max_prev_k = wick_inf.shift(1).rolling(k).max()

    bar_range = (high - low).replace(0.0, np.nan)
    recover_frac = (close - low) / bar_range

    is_decision_hour = (df.index.hour == _DECISION_HOUR).astype(float)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "wick_inf": wick_inf,
            "low_min_prev_k": low_min_prev_k,
            "wick_max_prev_k": wick_max_prev_k,
            "recover_frac": recover_frac,
            "is_decision_hour": is_decision_hour,
            "wick_margin": wick_inf - g * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, g, f, k):
    ind = indicators(df, g=g, f=f, k=k)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = df.index.hour

    cond_hour = hour == _DECISION_HOUR
    cond_new_low = low < ind["low_min_prev_k"]
    cond_wick_big_enough = ind["wick_inf"] >= g * ind["atr"]
    cond_wick_is_max = ind["wick_inf"] > ind["wick_max_prev_k"]
    cond_recovered = ind["recover_frac"] >= f

    entry_condition = (
        cond_hour
        & cond_new_low
        & cond_wick_big_enough
        & cond_wick_is_max
        & cond_recovered
    ).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    high_vals = high.to_numpy()
    close_vals = close.to_numpy()
    hour_vals = hour.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
        else:
            bars_since_entry = i - entry_idx

            early_exit = close_vals[i] > entry_high
            hold_done = bars_since_entry >= _HOLD_BARS
            forced_exit = hour_vals[i] >= _FORCED_EXIT_HOUR

            if early_exit or hold_done or forced_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
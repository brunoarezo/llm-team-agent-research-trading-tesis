import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),      # periodo EMA rápida
    "slow_n": (20, 100, "int"),    # periodo EMA lenta
    "slope_n": (5, 40, "int"),     # barras hacia atrás para medir la pendiente de la EMA lenta
    "max_hold": (20, 300, "int"),  # tenencia máxima en barras de 4h
}


def indicators(df, fast_n, slow_n, slope_n, max_hold):
    close = df["close"]

    ema_fast = close.ewm(span=fast_n, adjust=False).mean()
    ema_slow = close.ewm(span=slow_n, adjust=False).mean()
    slow_slope = ema_slow - ema_slow.shift(slope_n)
    fast_minus_slow = ema_fast - ema_slow

    out = pd.DataFrame(
        {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "slow_slope": slow_slope,
            "fast_minus_slow": fast_minus_slow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_n, slow_n, slope_n, max_hold):
    close = df["close"]
    ind = indicators(df, fast_n, slow_n, slope_n, max_hold)

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    slow_slope = ind["slow_slope"]

    # Condiciones evaluadas sobre barras cerradas (t-1); se desplazan un paso
    # para que la decisión tomada con el cierre de t-1 se ejecute en la
    # apertura de t. Así nunca se usa información no disponible aún.
    cond_entry_raw = (
        (ema_fast > ema_slow)
        & (slow_slope > 0)
        & (close > ema_fast)
    )
    cond_exit_raw = (close < ema_slow) | (ema_fast < ema_slow)

    raw_entry = cond_entry_raw.shift(1).fillna(False).astype(bool)
    raw_exit = cond_exit_raw.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit.to_numpy()
    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if raw_exit_vals[i] or bars_held >= max_hold:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits
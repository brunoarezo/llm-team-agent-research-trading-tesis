import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_box": (10, 50, "int"),
    "mid_frac": (0.1, 0.9, "float"),
    "giveback_frac": (0.1, 0.7, "float"),
    "hold_bars": (10, 50, "int"),
}


def indicators(df, n_box, mid_frac, giveback_frac, hold_bars):
    close = df["close"]
    # Techo (L) y pie (F) de la caja: max/min de los CIERRES de las n_box
    # barras previas a la actual (ya cerradas), nunca incluye la barra actual.
    L = close.rolling(window=n_box, min_periods=n_box).max().shift(1)
    F = close.rolling(window=n_box, min_periods=n_box).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["L"] = L
    out["F"] = F
    out["box_range"] = L - F
    return out


def generate_signals(df, n_box, mid_frac, giveback_frac, hold_bars):
    close = df["close"].to_numpy(copy=True)
    n = len(close)

    L_series = df["close"].rolling(window=n_box, min_periods=n_box).max().shift(1)
    F_series = df["close"].rolling(window=n_box, min_periods=n_box).min().shift(1)
    L = L_series.to_numpy(copy=True)
    F = F_series.to_numpy(copy=True)
    prev_L = L_series.shift(1).to_numpy(copy=True)  # L evaluado en t-1 => max(close[t-1-n_box..t-2])

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    L_frozen = 0.0
    F_frozen = 0.0
    P = 0.0
    bars_held = 0

    for t in range(n):
        if not in_pos:
            if t >= 1 and not math.isnan(L[t]) and not math.isnan(prev_L[t]):
                prev_close_was_below = close[t - 1] <= prev_L[t]
                if close[t] > L[t] and prev_close_was_below:
                    entries[t] = True
                    in_pos = True
                    entry_price = close[t]
                    L_frozen = L[t]
                    F_frozen = F[t]
                    P = close[t]
                    bars_held = 0
        else:
            bars_held += 1
            if close[t] > P:
                P = close[t]

            invalidation_level = L_frozen - mid_frac * (L_frozen - F_frozen)
            do_exit = False

            # (1) INVALIDACION tiene prevalencia si coincide con (2) en la misma barra.
            if close[t] <= invalidation_level:
                do_exit = True
            elif P > entry_price and close[t] <= (P - giveback_frac * (P - entry_price)):
                do_exit = True
            elif bars_held >= hold_bars:
                do_exit = True

            if do_exit:
                exits[t] = True
                in_pos = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
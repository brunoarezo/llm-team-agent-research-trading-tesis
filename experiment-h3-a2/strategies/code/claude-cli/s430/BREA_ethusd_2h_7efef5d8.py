import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "lookback_high": (20, 200, "int"),
    "min_toques": (1, 8, "int"),
    "hold_max": (6, 60, "int"),
    "atr_trail": (1.0, 6.0, "float"),
}

_ATR_PERIOD = 20
_TOUCH_TOL = 0.005  # 0.5% de tolerancia para considerar que una barra "tocó" el techo


def indicators(df, lookback_high, min_toques, hold_max, atr_trail):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n = len(df)
    lb = int(lookback_high)

    c = close.values.astype(float)
    h = high.values.astype(float)

    H = np.full(n, np.nan)
    toques = np.full(n, np.nan)

    if n > lb:
        # Ventana de cada barra i: posiciones [i-lb, i-1] (solo pasado, nunca la barra actual)
        close_windows = np.lib.stride_tricks.sliding_window_view(c, lb)[: n - lb]
        high_windows = np.lib.stride_tricks.sliding_window_view(h, lb)[: n - lb]

        Hw = close_windows.max(axis=1)  # H para cada i = lb..n-1
        tol = Hw * _TOUCH_TOL

        touch_mask = (high_windows >= (Hw[:, None] - tol[:, None])) & (
            close_windows <= Hw[:, None]
        )
        touches_w = touch_mask.sum(axis=1)

        H[lb:n] = Hw
        toques[lb:n] = touches_w

    # ATR(20) clásico, usando solo datos pasados (close.shift(1))
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD).mean()

    out = pd.DataFrame(
        {
            "resistance": H,
            "toques": toques,
            "atr": atr.values,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_high, min_toques, hold_max, atr_trail):
    ind = indicators(df, lookback_high, min_toques, hold_max, atr_trail)

    close = df["close"].values.astype(float)
    H = ind["resistance"].values
    toques = ind["toques"].values
    atr = ind["atr"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if (
                not math.isnan(H[i])
                and not math.isnan(toques[i])
                and close[i] > H[i]
                and toques[i] >= min_toques
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                highest_since_entry = close[i]
        else:
            if close[i] > highest_since_entry:
                highest_since_entry = close[i]

            bars_held = i - entry_idx

            if not math.isnan(atr[i]):
                trail_stop = highest_since_entry - atr_trail * atr[i]
            else:
                trail_stop = -np.inf

            if close[i] < trail_stop or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )
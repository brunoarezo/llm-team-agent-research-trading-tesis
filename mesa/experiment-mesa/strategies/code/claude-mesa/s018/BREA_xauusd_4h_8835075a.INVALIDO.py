import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (5, 30, "int"),
    "c": (0.3, 2.0, "float"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, w, c, k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y ATR50, calculados solo con informacion hasta t-1
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(window=50, min_periods=50).mean().shift(1)

    # Caja construida con las w barras que terminan en t-1 (incluye hora 00)
    box_hi = high.rolling(window=w, min_periods=w).max().shift(1)
    box_lo = low.rolling(window=w, min_periods=w).min().shift(1)
    box_width = box_hi - box_lo

    compressed = box_width <= (c * atr50)

    out = pd.DataFrame(
        {
            "box_hi": box_hi,
            "box_lo": box_lo,
            "box_width": box_width,
            "atr50": atr50,
            "compressed": compressed.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, c, k, hold_max):
    ind = indicators(df, w, c, k, hold_max)
    box_hi = ind["box_hi"]
    box_lo = ind["box_lo"]
    box_width = ind["box_width"]
    atr50 = ind["atr50"]
    close = df["close"]

    hours = df.index.hour

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid_entry_hours = (4, 8, 12, 16, 20)

    in_position = False
    entry_price = np.nan
    entry_box_hi = np.nan
    entry_box_width = np.nan
    bars_in_trade = 0

    close_vals = close.to_numpy()
    box_hi_vals = box_hi.to_numpy()
    box_lo_vals = box_lo.to_numpy()
    box_width_vals = box_width.to_numpy()
    atr50_vals = atr50.to_numpy()

    for t in range(n):
        h = hours[t]

        if in_position:
            bars_in_trade += 1
            if h != 0:
                c_t = close_vals[t]
                cond_a = c_t >= (entry_price + k * entry_box_width)
                cond_b = c_t < entry_box_hi
                cond_c = bars_in_trade >= hold_max
                if cond_a or cond_b or cond_c:
                    exits[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_box_hi = np.nan
                    entry_box_width = np.nan
                    bars_in_trade = 0
            continue

        # Solo se puede entrar si no hay posicion abierta
        if h in valid_entry_hours:
            bh = box_hi_vals[t]
            bl = box_lo_vals[t]
            bw = box_width_vals[t]
            atr = atr50_vals[t]

            if (
                not math.isnan(bh)
                and not math.isnan(bl)
                and not math.isnan(bw)
                and not math.isnan(atr)
                and atr > 0
                and bw <= (c * atr)
                and close_vals[t] > bh
            ):
                entries[t] = True
                in_position = True
                entry_price = close_vals[t]
                entry_box_hi = bh
                entry_box_width = bw
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
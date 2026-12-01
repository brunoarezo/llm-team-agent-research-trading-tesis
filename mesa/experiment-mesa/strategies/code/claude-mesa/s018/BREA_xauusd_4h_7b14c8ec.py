import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (5, 30, "int"),
    "c": (0.4, 1.0, "float"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, w, c, k, hold_max):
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

    # ATR de 50 barras, conocido solo hasta t-1
    atr50 = tr.rolling(50).mean().shift(1)

    # Caja formada por las w barras que terminan en t-1 (no incluye la barra t)
    box_hi = high.shift(1).rolling(w).max()
    box_lo = low.shift(1).rolling(w).min()
    width = box_hi - box_lo

    # Compresion adimensional, invariante en w: esperado ~1.0 para un paseo aleatorio
    comp = width / (atr50 * np.sqrt(w))

    out = pd.DataFrame(
        {
            "box_hi": box_hi,
            "box_lo": box_lo,
            "atr50": atr50,
            "width": width,
            "comp": comp,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, c, k, hold_max):
    ind = indicators(df, w, c, k, hold_max)

    close_v = df["close"].values
    box_hi_v = ind["box_hi"].values
    width_v = ind["width"].values
    comp_v = ind["comp"].values
    hours_v = df.index.hour.values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    allowed_entry_hours = {4, 8, 12, 16, 20}

    in_position = False
    target = None
    box_hi_at_entry = None
    bars_held = 0

    for i in range(n):
        h = hours_v[i]

        if in_position:
            bars_held += 1
            # la barra de 00:00 nunca cierra la posicion
            if h != 0:
                c_i = close_v[i]
                cond_a = c_i >= target
                cond_b = c_i < box_hi_at_entry
                cond_c = bars_held >= hold_max
                if cond_a or cond_b or cond_c:
                    exits.iloc[i] = True
                    in_position = False
                    target = None
                    box_hi_at_entry = None
                    bars_held = 0
        else:
            if h in allowed_entry_hours:
                bh = box_hi_v[i]
                cp = comp_v[i]
                wd = width_v[i]
                if not np.isnan(bh) and not np.isnan(cp) and not np.isnan(wd):
                    if cp <= c and close_v[i] > bh:
                        entries.iloc[i] = True
                        in_position = True
                        entry_price = close_v[i]
                        target = entry_price + k * wd
                        box_hi_at_entry = bh
                        bars_held = 0

    return entries, exits
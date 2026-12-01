import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_ventana": (5, 40, "int"),
    "rango_mult": (1.1, 2.5, "float"),
    "cierre_tramo": (0.1, 0.4, "float"),
    "ma_estructura": (30, 150, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, rango_ventana, rango_mult, cierre_tramo, ma_estructura, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    avg_range = bar_range.rolling(rango_ventana).mean()
    range_ratio = bar_range / avg_range

    denom = bar_range.replace(0.0, np.nan)
    close_position = (close - low) / denom

    bar_return = close - open_

    ma_close = close.rolling(ma_estructura).mean()

    mid_price = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["ma_close"] = ma_close
    out["mid_price"] = mid_price
    return out


def generate_signals(df, rango_ventana, rango_mult, cierre_tramo, ma_estructura, hold_bars):
    ind = indicators(df, rango_ventana, rango_mult, cierre_tramo, ma_estructura, hold_bars)

    close = df["close"]

    expanded_range = ind["range_ratio"] > rango_mult
    low_close = ind["close_position"] < cierre_tramo
    negative_bar = ind["bar_return"] < 0
    structure_ok = close > ind["ma_close"]

    entries = expanded_range & low_close & negative_bar & structure_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    mid_vals = ind["mid_price"].to_numpy()
    close_vals = close.to_numpy()

    last_exit_covered = -1
    for i in entry_idx:
        if i <= last_exit_covered:
            continue
        target_mid = mid_vals[i]
        exit_pos = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > target_mid:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_j
        exits.iloc[exit_pos] = True
        last_exit_covered = exit_pos

    return entries, exits
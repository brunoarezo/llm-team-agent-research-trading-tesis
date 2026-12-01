import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # ventana para el ATR (media del true range)
    "exp_mult": (1.2, 4.0, "float"),  # umbral de expansion: tr/atr >= exp_mult
    "range_frac": (0.15, 0.5, "float"),  # fraccion del rango de la barra que define "tercio inferior"
    "norm_mult": (0.5, 1.2, "float"), # umbral de normalizacion: tr < norm_mult * atr dispara salida
    "hold_max": (2, 30, "int"),       # numero maximo de barras en posicion
}


def indicators(df, atr_n, exp_mult, range_frac, norm_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    tr_atr_ratio = tr / atr

    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["tr_atr_ratio"] = tr_atr_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_n, exp_mult, range_frac, norm_mult, hold_max):
    ind = indicators(df, atr_n, exp_mult, range_frac, norm_mult, hold_max)

    tr = ind["tr"]
    atr = ind["atr"]
    close_pos = ind["close_pos"]

    raw_entry = (
        (ind["tr_atr_ratio"] >= exp_mult)
        & (close_pos < range_frac)
        & atr.notna()
        & tr.notna()
        & close_pos.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.values
    tr_vals = tr.values
    atr_vals = atr.values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            tr_i = tr_vals[i]
            atr_i = atr_vals[i]
            normalized = (
                not np.isnan(tr_i) and not np.isnan(atr_i) and tr_i < norm_mult * atr_i
            )
            timed_out = bars_in_position >= hold_max
            if normalized or timed_out:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
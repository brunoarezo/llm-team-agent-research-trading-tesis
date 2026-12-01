import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "close_pos": (0.5, 0.95, "float"),
    "mom_n": (2, 20, "int"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, atr_n, range_mult, close_pos, mom_n, hold_bars):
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
    atr = tr.rolling(atr_n).mean()

    bar_range = high - low
    range_vs_atr = bar_range / atr
    close_position = (close - low) / bar_range.replace(0, np.nan)
    momentum = close - close.shift(mom_n)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_vs_atr": range_vs_atr,
            "close_position": close_position,
            "momentum": momentum,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, close_pos, mom_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Todo referido a la barra previa (señal), disponible al cerrarse dicha barra.
    sig_high = high.shift(1)
    sig_low = low.shift(1)
    sig_close = close.shift(1)
    sig_range = sig_high - sig_low
    # ATR calculado con datos hasta la barra anterior a la de señal (evita que
    # la propia barra de expansión infle su propio umbral de comparación).
    atr_ref = atr.shift(2)

    cond_a = sig_range > (range_mult * atr_ref)
    cond_b = sig_close >= (sig_low + close_pos * sig_range)
    cond_c = sig_close > close.shift(1 + mom_n)

    raw_entry = (cond_a & cond_b & cond_c).fillna(False).to_numpy()
    sig_low_vals = sig_low.to_numpy()
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    stop_low = -np.inf

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            exit_now = (bars_in_pos >= hold_bars) or (close_vals[i] < stop_low)
            if exit_now:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0
                stop_low = -np.inf
                continue

        if not in_pos and raw_entry[i]:
            entries[i] = True
            in_pos = True
            bars_in_pos = 0
            stop_low = sig_low_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
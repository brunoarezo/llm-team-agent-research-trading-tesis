import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "compress_n": (3, 20, "int"),
    "pct_compress": (0.05, 0.40, "float"),
    "hist_window": (50, 300, "int"),
    "hold_max": (3, 60, "int"),
}


def indicators(df, compress_n, pct_compress, hist_window, hold_max):
    compress_n = int(compress_n)
    hist_window = int(hist_window)

    high_n = df["high"].rolling(compress_n).max()
    low_n = df["low"].rolling(compress_n).min()
    range_n = high_n - low_n

    # Percentil histórico del rango actual dentro de su propia ventana pasada
    # (sin incluir información futura: rolling estándar, sin center=True).
    def _pct_rank(x):
        last = x[-1]
        return (x < last).mean()

    range_percentile = range_n.rolling(hist_window).apply(_pct_rank, raw=True)

    is_compressed = range_percentile <= pct_compress

    # Nivel de ruptura: máximo del rango comprimido, fijado ANTES de la barra
    # de ruptura (se usa el valor de la barra anterior, ya cerrada).
    breakout_level = high_n.shift(1)
    compressed_prev = is_compressed.shift(1)

    out = pd.DataFrame(index=df.index)
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["range_n"] = range_n
    out["range_percentile"] = range_percentile
    out["is_compressed"] = is_compressed
    out["breakout_level"] = breakout_level
    out["compressed_prev"] = compressed_prev
    return out


def generate_signals(df, compress_n, pct_compress, hist_window, hold_max):
    ind = indicators(df, compress_n, pct_compress, hist_window, hold_max)

    breakout_level = ind["breakout_level"]
    compressed_prev = ind["compressed_prev"].fillna(False).astype(bool)
    close = df["close"]

    valid = breakout_level.notna()

    raw_entry = (
        valid
        & compressed_prev
        & (close > breakout_level)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_level = np.nan
    hold_max_i = int(hold_max)

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    level_vals = breakout_level.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_level = level_vals[i]
        else:
            bars_in_trade += 1
            false_breakout = close_vals[i] < entry_level
            time_exit = bars_in_trade >= hold_max_i
            if false_breakout or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_level = np.nan

    return entries, exits
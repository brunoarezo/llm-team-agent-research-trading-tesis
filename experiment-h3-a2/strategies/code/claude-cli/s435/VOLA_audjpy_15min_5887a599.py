import pandas as pd
import numpy as np

PARAM_SPACE = {
    "compress_window": (6, 24, "int"),
    "compress_mult": (1.2, 2.2, "float"),
    "atr_window": (14, 96, "int"),
    "trail_mult": (1.5, 3.5, "float"),
    "max_hold": (8, 40, "int"),
}


def indicators(df, compress_window, compress_mult, atr_window, trail_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    # Rango total de las últimas compress_window barras CERRADAS (incluye la actual como última cerrada
    # en el momento de evaluar la barra), usado para detectar compresión.
    range_high = high.rolling(compress_window, min_periods=compress_window).max()
    range_low = low.rolling(compress_window, min_periods=compress_window).min()
    range_total = range_high - range_low

    is_compressed = range_total < (compress_mult * atr)

    # Nivel de ruptura: máximo de las compress_window barras PREVIAS a la actual (excluye la barra actual),
    # calculado solo con información ya cerrada antes de esta barra.
    breakout_level = high.shift(1).rolling(compress_window, min_periods=compress_window).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_total"] = range_total
    out["is_compressed"] = is_compressed.astype(float)
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, compress_window, compress_mult, atr_window, trail_mult, max_hold):
    ind = indicators(df, compress_window, compress_mult, atr_window, trail_mult, max_hold)
    close = df["close"]

    compressed_prev = ind["is_compressed"].shift(1).fillna(False).astype(bool)
    breakout_level = ind["breakout_level"]
    atr = ind["atr"]

    raw_entry = compressed_prev & (close > breakout_level) & breakout_level.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    peak_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                peak_close = close_vals[i]
        else:
            if close_vals[i] > peak_close:
                peak_close = close_vals[i]

            cur_atr = atr_vals[i]
            trail_stop_hit = (
                not np.isnan(cur_atr)
                and close_vals[i] < (peak_close - trail_mult * cur_atr)
            )
            time_hit = (i - entry_idx) >= max_hold

            if trail_stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                peak_close = -np.inf

    return entries, exits
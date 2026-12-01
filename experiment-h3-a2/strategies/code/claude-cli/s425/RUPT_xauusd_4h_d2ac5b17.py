import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (15, 90, "int"),
    "comp_mult": (0.5, 1.3, "float"),
    "atr_n": (7, 40, "int"),
    "chandelier_mult": (1.0, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, entry_n, comp_mult, atr_n, chandelier_mult):
    high = df["high"]
    close = df["close"]

    # Canal de ruptura: máximo de los high de las entry_n barras previas,
    # excluyendo la barra actual.
    channel_high = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()

    # ATR corto y ATR largo (5x) para medir compresión de volatilidad.
    atr_short = _atr(df, atr_n)
    atr_long = _atr(df, atr_n * 5)

    atr_short_prev = atr_short.shift(1)
    atr_long_prev = atr_long.shift(1)

    compression_threshold = comp_mult * atr_long_prev
    is_compressed = atr_short_prev < compression_threshold

    breakout = close > channel_high

    out = pd.DataFrame(index=df.index)
    out["channel_high"] = channel_high
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["atr_short_prev"] = atr_short_prev
    out["compression_threshold"] = compression_threshold
    out["is_compressed"] = is_compressed.astype(float)
    out["breakout"] = breakout.astype(float)
    return out


def generate_signals(df, entry_n, comp_mult, atr_n, chandelier_mult):
    ind = indicators(df, entry_n, comp_mult, atr_n, chandelier_mult)

    raw_entry = (ind["breakout"] > 0.5) & (ind["is_compressed"] > 0.5)
    raw_entry = raw_entry.fillna(False)

    atr_short = ind["atr_short"]
    high = df["high"]
    close = df["close"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    running_max = np.nan

    raw_entry_arr = raw_entry.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr_short.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                running_max = high_arr[i]
            continue

        # Posición abierta: actualizar el máximo con el high de la barra actual.
        if high_arr[i] > running_max:
            running_max = high_arr[i]

        atr_val = atr_arr[i]
        if np.isnan(atr_val):
            continue

        stop_level = running_max - chandelier_mult * atr_val

        if close_arr[i] < stop_level:
            exits[i] = True
            in_position = False
            running_max = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
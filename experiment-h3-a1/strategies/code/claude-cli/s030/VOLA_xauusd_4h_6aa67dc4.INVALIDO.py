import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (5, 30, "int"),      # ventana corta: ATR rápido y lookback de ruptura
    "q": (30, 100, "int"),    # ventana larga: ATR lento y promedio de volumen
    "c": (0.3, 0.9, "float"), # umbral de compresión (ATR_p / ATR_q)
    "v": (1.0, 3.0, "float"), # múltiplo de volumen exigido en la ruptura
    "m": (1.0, 5.0, "float"), # múltiplo de ATR_p para el trailing stop
}


def indicators(df, p, q, c, v, m):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_p = tr.rolling(p).mean()
    atr_q = tr.rolling(q).mean()
    compression_ratio = atr_p / atr_q

    # nivel de ruptura y volumen medio calculados con barras PREVIAS (shift(1))
    breakout_level = high.shift(1).rolling(p).max()
    volume_avg = volume.shift(1).rolling(q).mean()
    volume_ratio = volume / volume_avg

    out = pd.DataFrame(
        {
            "atr_p": atr_p,
            "atr_q": atr_q,
            "compression_ratio": compression_ratio,
            "breakout_level": breakout_level,
            "volume_avg": volume_avg,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, p, q, c, v, m):
    ind = indicators(df, p, q, c, v, m)

    close = df["close"].values
    high = df["high"].values
    atr_p = ind["atr_p"].values
    breakout_level = ind["breakout_level"].values

    compressed = ind["compression_ratio"] < c
    # la compresión debe haber ocurrido en ALGUNA de las p barras previas,
    # no exactamente en la barra de ruptura (si no, se contradicen: la barra
    # de ruptura expande el rango y ya no está comprimida en ese instante)
    compressed_recent = (
        compressed.shift(1).rolling(p, min_periods=1).max().fillna(0).astype(bool)
    )

    breakout = ind["breakout_level"].notna() & (df["close"] > ind["breakout_level"])
    vol_ok = ind["volume_ratio"] > v

    raw_entry = (compressed_recent & breakout & vol_ok).values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = np.nan
    entry_breakout_level = np.nan
    below_count = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries.iloc[i] = True
                in_position = True
                highest_since_entry = high[i]
                entry_breakout_level = breakout_level[i]
                below_count = 0
        else:
            if high[i] > highest_since_entry:
                highest_since_entry = high[i]

            trail_stop = highest_since_entry - m * atr_p[i]
            hit_trail = (not np.isnan(trail_stop)) and close[i] < trail_stop

            if not np.isnan(entry_breakout_level) and close[i] < entry_breakout_level:
                below_count += 1
            else:
                below_count = 0
            forced_exit = below_count >= 2

            if hit_trail or forced_exit:
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = np.nan
                entry_breakout_level = np.nan
                below_count = 0

    return entries, exits
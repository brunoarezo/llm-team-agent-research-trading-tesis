import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_len": (15, 250, "int"),
    "sma_len": (50, 600, "int"),
    "trail_atr": (1.5, 8.0, "float"),
    "atr_len": (10, 100, "int"),
}


def indicators(df, canal_len, sma_len, trail_atr, atr_len):
    canal_len = int(canal_len)
    sma_len = int(sma_len)
    atr_len = int(atr_len)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Máximo de los cierres de las `canal_len` barras PREVIAS (excluye la
    # barra actual para no comparar el cierre contra sí mismo).
    channel_max = close.rolling(canal_len).max().shift(1)

    sma = close.rolling(sma_len).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    return pd.DataFrame(
        {
            "channel_max": channel_max,
            "sma": sma,
            "atr": atr,
        },
        index=df.index,
    )


def generate_signals(df, canal_len, sma_len, trail_atr, atr_len):
    ind = indicators(df, canal_len, sma_len, trail_atr, atr_len)
    close = df["close"]
    channel_max = ind["channel_max"]
    sma = ind["sma"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_close = np.nan

    close_vals = close.to_numpy()
    channel_vals = channel_max.to_numpy()
    sma_vals = sma.to_numpy()
    atr_vals = atr.to_numpy()

    for i in range(n):
        if (
            np.isnan(channel_vals[i])
            or np.isnan(sma_vals[i])
            or np.isnan(atr_vals[i])
        ):
            continue

        c = close_vals[i]

        if not in_position:
            if c > channel_vals[i] and c > sma_vals[i]:
                entries.iat[i] = True
                in_position = True
                highest_close = c
        else:
            if c > highest_close:
                highest_close = c
            stop_level = highest_close - trail_atr * atr_vals[i]
            if c < stop_level or c < sma_vals[i]:
                exits.iat[i] = True
                in_position = False
                highest_close = np.nan

    return entries, exits
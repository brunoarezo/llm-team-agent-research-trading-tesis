import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ema_len": (30, 300, "int"),
    "donchian_n": (10, 150, "int"),
    "atr_mult": (1.0, 5.0, "float"),
    "atr_len": (10, 150, "int"),
}


def indicators(df, ema_len, donchian_n, atr_mult, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema = close.ewm(span=ema_len, adjust=False).mean()

    donchian_high = close.rolling(donchian_n).max()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=atr_len, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["donchian_high"] = donchian_high
    out["atr"] = atr
    out["is_breakout"] = (close >= donchian_high)
    out["above_ema"] = close > ema
    return out


def generate_signals(df, ema_len, donchian_n, atr_mult, atr_len):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, ema_len, donchian_n, atr_mult, atr_len)
    ema = ind["ema"]
    donchian_high = ind["donchian_high"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pos_high = np.nan  # highest high desde la entrada
    quarantine_level = -np.inf  # nivel que hay que superar para reenganchar tras un corte

    close_v = close.values
    high_v = high.values
    ema_v = ema.values
    don_v = donchian_high.values
    atr_v = atr.values

    for i in range(n):
        c = close_v[i]
        h = high_v[i]
        e = ema_v[i]
        d = don_v[i]
        a = atr_v[i]

        if not in_position:
            if (
                not np.isnan(e)
                and not np.isnan(d)
                and not np.isnan(a)
                and c > e
                and c >= d
                and c > quarantine_level
            ):
                entries[i] = True
                in_position = True
                pos_high = h
        else:
            # actualizar el máximo alcanzado dentro de la posición
            if h > pos_high:
                pos_high = h

            chandelier_stop = pos_high - atr_mult * a
            backup_stop = c < e

            if (c < chandelier_stop) or backup_stop:
                exits[i] = True
                in_position = False
                quarantine_level = pos_high
                pos_high = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
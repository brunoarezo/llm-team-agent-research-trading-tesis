import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_len": (200, 1500, "int"),
    "trail_atr": (2.0, 16.0, "float"),
    "atr_len": (20, 150, "int"),
}


def indicators(df, don_len, trail_atr, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Maximo estructural: maximo de los high de las don_len barras cerradas
    # previas, excluyendo la barra actual.
    prior_high = high.shift(1)
    donchian_high = prior_high.rolling(window=don_len, min_periods=don_len).max()

    # ATR clasico sobre barras cerradas (Wilder), en puntos de precio.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, min_periods=atr_len, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["atr"] = atr
    out["stop_distance"] = trail_atr * atr
    return out


def generate_signals(df, don_len, trail_atr, atr_len):
    close = df["close"]
    ind = indicators(df, don_len, trail_atr, atr_len)
    donchian_high = ind["donchian_high"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    donchian_vals = donchian_high.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    max_close_since_entry = -np.inf

    for t in range(n):
        c = close_vals[t]
        if np.isnan(c):
            continue

        if in_position:
            if c > max_close_since_entry:
                max_close_since_entry = c

            a = atr_vals[t]
            if not np.isnan(a):
                stop_level = max_close_since_entry - trail_atr * a
                if c <= stop_level:
                    exits[t] = True
                    in_position = False
                    max_close_since_entry = -np.inf
        else:
            dh = donchian_vals[t]
            if not np.isnan(dh) and c > dh:
                entries[t] = True
                in_position = True
                max_close_since_entry = c

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
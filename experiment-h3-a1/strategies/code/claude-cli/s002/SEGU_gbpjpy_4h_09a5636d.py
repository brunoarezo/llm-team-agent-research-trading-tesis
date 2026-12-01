import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (20, 80, "int"),
    "sma_n": (50, 250, "int"),
    "atr_n": (7, 30, "int"),
    "trail_atr": (1.5, 5.0, "float"),
}


def indicators(df, canal_n, sma_n, atr_n, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    rolling_max_close = close.shift(1).rolling(canal_n).max()
    sma = close.rolling(sma_n).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_close"] = rolling_max_close
    out["sma"] = sma
    out["atr"] = atr
    return out


def generate_signals(df, canal_n, sma_n, atr_n, trail_atr):
    ind = indicators(df, canal_n, sma_n, atr_n, trail_atr)
    close = df["close"]
    high = df["high"]

    rolling_max_close = ind["rolling_max_close"]
    sma = ind["sma"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = -np.inf

    for i in range(n):
        c = close.iloc[i]
        h = high.iloc[i]

        if in_position:
            if h > highest_since_entry:
                highest_since_entry = h

            atr_val = atr.iloc[i]
            sma_val = sma.iloc[i]

            chandelier_stop = (
                highest_since_entry - trail_atr * atr_val
                if not np.isnan(atr_val)
                else np.nan
            )

            exit_trailing = (not np.isnan(chandelier_stop)) and (c < chandelier_stop)
            exit_regime = (not np.isnan(sma_val)) and (c < sma_val)

            if exit_trailing or exit_regime:
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = -np.inf
        else:
            rmax = rolling_max_close.iloc[i]
            sma_val = sma.iloc[i]

            if np.isnan(rmax) or np.isnan(sma_val):
                continue

            cond_breakout = c > rmax
            cond_trend = c > sma_val

            if cond_breakout and cond_trend:
                entries.iloc[i] = True
                in_position = True
                highest_since_entry = h

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 22, "int"),
    "trend_n": (30, 200, "int"),
    "hold_bars": (4, 30, "int"),
}

def indicators(df, entry_hour, trend_n, hold_bars):
    sma = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    hour = df.index.hour
    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hour"] = hour
    out["above_sma"] = (df["close"] > sma).astype(float)
    return out

def generate_signals(df, entry_hour, trend_n, hold_bars):
    close = df["close"]
    sma = close.rolling(trend_n, min_periods=trend_n).mean()
    above = close > sma
    hour = pd.Series(df.index.hour, index=df.index)

    entries = (hour == entry_hour) & above
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    above_arr = above.to_numpy()

    for pos in entry_positions:
        target = pos + hold_bars
        exit_pos = None
        # salida anticipada si la tendencia se rompe en barras posteriores a la entrada
        limit = min(target, n - 1)
        for j in range(pos + 1, limit + 1):
            if not above_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            if target < n:
                exit_pos = target
            else:
                exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits
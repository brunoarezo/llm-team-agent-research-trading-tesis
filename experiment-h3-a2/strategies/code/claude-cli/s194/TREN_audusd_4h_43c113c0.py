import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (8, 40, "int"),
    "ma_lenta": (50, 120, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_fast = close.rolling(ma_rapida).mean()
    sma_slow = close.rolling(ma_lenta).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_norm = atr / close
    atr_norm_ma = atr_norm.rolling(atr_n).mean()

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "atr": atr,
            "atr_norm": atr_norm,
            "atr_norm_ma": atr_norm_ma,
            "sma_diff": sma_fast - sma_slow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_rapida, ma_lenta, atr_n, stop_atr):
    ind = indicators(df, ma_rapida, ma_lenta, atr_n, stop_atr)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    atr = ind["atr"]
    atr_norm = ind["atr_norm"]
    atr_norm_ma = ind["atr_norm_ma"]
    close = df["close"]

    cross_up = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    cross_down = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
    expansion = atr_norm > atr_norm_ma

    raw_entry = cross_up & expansion

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_entry_vals = raw_entry.fillna(False).values
    cross_down_vals = cross_down.fillna(False).values
    atr_vals = atr.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            stop_level = entry_price - stop_atr * entry_atr
            if cross_down_vals[i] or close_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits
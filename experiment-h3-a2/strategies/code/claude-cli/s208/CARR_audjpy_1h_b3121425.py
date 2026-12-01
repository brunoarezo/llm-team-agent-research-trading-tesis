import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "atr_n": (5, 30, "int"),
    "pct_rango": (0.1, 0.6, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, hora_entrada, atr_n, pct_rango, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_ratio = atr / close

    min_p = max(atr_n * 2, 50)
    atr_ratio_threshold = atr_ratio.rolling(500, min_periods=min_p).quantile(pct_rango)

    sma_close = close.rolling(ma_n, min_periods=ma_n).mean()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_ratio": atr_ratio,
            "atr_ratio_threshold": atr_ratio_threshold,
            "sma_close": sma_close,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, atr_n, pct_rango, ma_n, hold_bars):
    ind = indicators(df, hora_entrada, atr_n, pct_rango, ma_n, hold_bars)
    close = df["close"]

    base_cond = (
        (ind["hour"] == hora_entrada)
        & (ind["atr_ratio"] < ind["atr_ratio_threshold"])
        & (close > ind["sma_close"])
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    base_vals = base_cond.values
    close_vals = close.values
    ma_vals = ind["sma_close"].values

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            ma_i = ma_vals[i]
            time_exit = bars_since_entry >= hold_bars
            ma_exit = (not np.isnan(ma_i)) and (close_vals[i] < ma_i)
            if time_exit or ma_exit:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if base_vals[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
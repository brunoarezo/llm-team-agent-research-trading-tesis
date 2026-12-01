import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 80, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["atr"] = atr
    out["stop_dist"] = atr * stop_atr
    return out


def generate_signals(df, ma_rapida, ma_lenta, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_rapida, ma_lenta, atr_n, stop_atr)

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    stop_dist = ind["stop_dist"]

    entry_cond = (
        (close > sma_rapida)
        & (close > sma_lenta)
        & (sma_rapida > sma_lenta)
    )

    exit_ma_cond = close < sma_rapida

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_since_entry = np.nan

    close_vals = close.values
    entry_vals = entry_cond.values
    exit_ma_vals = exit_ma_cond.values
    stop_dist_vals = stop_dist.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                in_position = True
                max_since_entry = close_vals[i]
                entries.iloc[i] = True
        else:
            if close_vals[i] > max_since_entry:
                max_since_entry = close_vals[i]

            trailing_stop_hit = False
            if not np.isnan(stop_dist_vals[i]):
                trailing_stop_hit = close_vals[i] < (max_since_entry - stop_dist_vals[i])

            if exit_ma_vals[i] or trailing_stop_hit:
                exits.iloc[i] = True
                in_position = False
                max_since_entry = np.nan

    return entries, exits
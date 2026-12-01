import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (40, 300, "int"),
    "pull_n": (3, 20, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "max_hold": (8, 100, "int"),
}


def indicators(df, trend_n, pull_n, pull_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    roll_high = high.rolling(pull_n).max()
    roll_low = low.rolling(pull_n).min()

    high_pos = high.rolling(pull_n).apply(lambda x: x.argmax(), raw=True)
    low_pos = low.rolling(pull_n).apply(lambda x: x.argmin(), raw=True)

    pullback_depth = roll_high - roll_low
    pullback_threshold = pull_atr * atr14

    high_before_low = high_pos < low_pos

    uptrend = close > sma_trend
    pullback_condition = (pullback_depth >= pullback_threshold) & high_before_low

    resumption = close > high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    out["uptrend"] = uptrend
    out["pullback_condition"] = pullback_condition
    out["resumption"] = resumption
    return out


def generate_signals(df, trend_n, pull_n, pull_atr, max_hold):
    ind = indicators(df, trend_n, pull_n, pull_atr, max_hold)

    entry_signal = (
        ind["uptrend"].fillna(False)
        & ind["pullback_condition"].fillna(False)
        & ind["resumption"].fillna(False)
    )

    # Entrada en la apertura de t+1: desplazamos la señal una barra hacia adelante.
    entries = entry_signal.shift(1).fillna(False)
    entries = entries.astype(bool)

    close = df["close"]
    sma_trend = ind["sma_trend"]
    roll_high_at_signal = ind["roll_high"].shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    pullback_target = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_trend.to_numpy()
    pullback_target_arr = roll_high_at_signal.to_numpy()

    for i in range(n):
        if in_position:
            held = i - entry_idx
            cond_target = (not np.isnan(pullback_target)) and close_arr[i] > pullback_target
            cond_trend = (not np.isnan(sma_arr[i])) and close_arr[i] < sma_arr[i]
            cond_hold = held >= max_hold
            if cond_target or cond_trend or cond_hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                pullback_target = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            pullback_target = pullback_target_arr[i]

    return entries, exits
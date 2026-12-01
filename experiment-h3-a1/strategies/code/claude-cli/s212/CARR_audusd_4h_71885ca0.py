import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (30, 100, "int"),
    "ma_short": (5, 25, "int"),
    "pend_n": (3, 20, "int"),
    "dd_max": (0.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_long, ma_short, pend_n, dd_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_short = close.rolling(ma_short).mean()
    sma_long = close.rolling(ma_long).mean()

    slope_long = sma_long - sma_long.shift(pend_n)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    rolling_max = close.rolling(ma_long).max()
    drawdown = rolling_max - close
    dd_threshold = dd_max * atr14

    structure_intact = (close > sma_long) & (slope_long > 0)
    shallow_pullback = (close < sma_short) & (drawdown < dd_threshold)

    out = pd.DataFrame(
        {
            "sma_short": sma_short,
            "sma_long": sma_long,
            "slope_long": slope_long,
            "atr14": atr14,
            "rolling_max": rolling_max,
            "drawdown": drawdown,
            "dd_threshold": dd_threshold,
            "structure_intact": structure_intact.astype(float),
            "shallow_pullback": shallow_pullback.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, ma_short, pend_n, dd_max, hold_max):
    ind = indicators(df, ma_long, ma_short, pend_n, dd_max, hold_max)

    close = df["close"].to_numpy()
    sma_short = ind["sma_short"].to_numpy()
    sma_long = ind["sma_long"].to_numpy()

    entry_raw = (
        (ind["structure_intact"] > 0.5) & (ind["shallow_pullback"] > 0.5)
    ).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1

            valid = not np.isnan(sma_short[i]) and not np.isnan(sma_long[i])
            recovered = valid and (close[i] > sma_short[i])
            broken = valid and (close[i] < sma_long[i])
            timed_out = bars_held >= hold_max

            if recovered or broken or timed_out:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
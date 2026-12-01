import pandas as pd
import numpy as np

PARAM_SPACE = {
    "contract_bars": (1, 6, "int"),
    "contract_mult": (0.3, 0.9, "float"),
    "vol_n": (10, 40, "int"),
    "trend_n": (20, 100, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, contract_bars, contract_mult, vol_n, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    avg_range = rng.rolling(window=vol_n, min_periods=vol_n).mean()
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    range_ratio = rng / avg_range
    contracted = (rng < (contract_mult * avg_range)).astype(float)
    contracted_count = contracted.rolling(window=contract_bars, min_periods=contract_bars).sum()

    trend_dist = close - trend_ma
    momentum = close - close.shift(1)

    out = pd.DataFrame(
        {
            "range": rng,
            "avg_range": avg_range,
            "range_ratio": range_ratio,
            "trend_ma": trend_ma,
            "trend_dist": trend_dist,
            "momentum": momentum,
            "contracted_count": contracted_count,
        },
        index=df.index,
    )
    return out


def generate_signals(df, contract_bars, contract_mult, vol_n, trend_n, hold_bars):
    ind = indicators(df, contract_bars, contract_mult, vol_n, trend_n, hold_bars)

    contracted_confirmed = (ind["contracted_count"] == contract_bars).fillna(False)
    trend_ok = (ind["trend_dist"] > 0).fillna(False)
    momentum_ok = (ind["momentum"] > 0).fillna(False)
    expansion = (ind["range_ratio"] > 2.0).fillna(False)

    raw_signal = contracted_confirmed & trend_ok & momentum_ok

    # Entrada al abrir la barra siguiente a la confirmacion de la senal.
    entries = raw_signal.shift(1, fill_value=False)

    n = len(df)
    entries_arr = entries.values
    expansion_arr = expansion.values

    exits_vals = [False] * n
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_bars or expansion_arr[i]:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits
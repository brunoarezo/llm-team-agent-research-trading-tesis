import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "c": (3, 15, "int"),
    "n": (20, 100, "int"),
    "p": (10.0, 50.0, "float"),
    "d": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, c, n, p, d, hold_max):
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

    atr_c = tr.rolling(window=c, min_periods=c).mean()

    pct_rank = atr_c.rolling(window=n, min_periods=n).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    donchian_high_prev = high.shift(1).rolling(window=d, min_periods=d).max()
    donchian_low_prev = low.shift(1).rolling(window=d, min_periods=d).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_compresion"] = atr_c
    out["percentil_atr"] = pct_rank
    out["max_d_prev"] = donchian_high_prev
    out["min_d_prev"] = donchian_low_prev

    return out


def generate_signals(df, c, n, p, d, hold_max):
    ind = indicators(df, c, n, p, d, hold_max)
    close = df["close"]

    compresion = ind["percentil_atr"] <= p
    ruptura = close > ind["max_d_prev"]

    entry_signal = (compresion & ruptura).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    min_d_prev = ind["min_d_prev"]

    entry_positions = np.where(entry_signal.values)[0]
    entry_set = set(entry_positions.tolist())

    n_bars = len(df)
    for i in range(n_bars):
        if not in_position:
            if i in entry_set:
                if i + 1 < n_bars:
                    entries.iloc[i + 1] = True
                    in_position = True
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            stop_hit = (
                not pd.isna(min_d_prev.iloc[i]) and close.iloc[i] < min_d_prev.iloc[i]
            )
            time_hit = bars_in_trade >= hold_max
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (60, 220, "int"),
    "ma_fast": (10, 40, "int"),
    "pull_max": (0.5, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ma_long, ma_fast, pull_max, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()
    sma_fast = close.rolling(ma_fast, min_periods=ma_fast).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    rolling_max = close.rolling(ma_fast, min_periods=ma_fast).max()
    pullback = rolling_max - close
    pullback_atr = pullback / atr.replace(0, np.nan)

    carry_estructura = close > sma_long
    retroceso_somero = (
        (close < sma_fast) & (pullback_atr >= 0) & (pullback_atr <= pull_max)
    )

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_fast"] = sma_fast
    out["atr"] = atr
    out["rolling_max"] = rolling_max
    out["pullback"] = pullback
    out["pullback_atr"] = pullback_atr
    out["carry_estructura"] = carry_estructura.astype(float)
    out["retroceso_somero"] = retroceso_somero.astype(float)
    return out


def generate_signals(df, ma_long, ma_fast, pull_max, hold_bars, stop_atr):
    ind = indicators(df, ma_long, ma_fast, pull_max, hold_bars, stop_atr)
    close = df["close"]

    setup = (ind["carry_estructura"] > 0) & (ind["retroceso_somero"] > 0)
    sma_fast = ind["sma_fast"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_v = close.to_numpy()
    setup_v = setup.to_numpy()
    sma_fast_v = sma_fast.to_numpy()
    atr_v = atr.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if setup_v[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_v[i]
        else:
            recovered = (not np.isnan(sma_fast_v[i])) and (close_v[i] > sma_fast_v[i])
            timed_out = (i - entry_idx) >= hold_bars
            stopped = (not np.isnan(atr_v[entry_idx])) and (
                close_v[i] < entry_price - stop_atr * atr_v[entry_idx]
            )

            if recovered or timed_out or stopped:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
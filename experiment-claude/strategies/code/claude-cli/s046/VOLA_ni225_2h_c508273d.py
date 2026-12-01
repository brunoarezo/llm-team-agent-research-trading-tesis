import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "lookback": (200, 800, "int"),
    "entry_pct": (10.0, 40.0, "float"),
    "sma_period": (10, 30, "int"),
    "hold_max": (12, 48, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, atr_period, lookback, entry_pct, sma_period, hold_max):
    atr = _atr(df, atr_period)
    sma = df["close"].rolling(sma_period, min_periods=sma_period).mean()

    atr_pctile_rank = atr.rolling(lookback, min_periods=atr_period).apply(
        lambda x: (x[-1] > x).mean() * 100.0, raw=True
    )
    atr_median = atr.rolling(lookback, min_periods=atr_period).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["atr_pctile_rank"] = atr_pctile_rank
    out["atr_median"] = atr_median
    out["entry_threshold_pct"] = entry_pct
    out["above_sma"] = df["close"] > sma
    out["stop_level"] = sma - atr
    return out


def generate_signals(df, atr_period, lookback, entry_pct, sma_period, hold_max):
    ind = indicators(df, atr_period, lookback, entry_pct, sma_period, hold_max)

    compressed = ind["atr_pctile_rank"] <= entry_pct
    above_sma = df["close"] > ind["sma"]

    entries = (compressed & above_sma).fillna(False)

    atr_expanded = ind["atr"] > ind["atr_median"]
    below_stop = df["close"] < ind["stop_level"]

    n = len(df)
    entries_arr = entries.to_numpy()
    atr_expanded_arr = atr_expanded.fillna(False).to_numpy()
    below_stop_arr = below_stop.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            should_exit = atr_expanded_arr[i] or below_stop_arr[i] or (bars_held >= hold_max)
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
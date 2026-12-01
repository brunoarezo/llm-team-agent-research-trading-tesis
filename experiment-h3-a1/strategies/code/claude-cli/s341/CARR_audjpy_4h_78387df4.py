import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (10, 60, "int"),
    "look": (5, 30, "int"),
    "k_pull": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_len, look, k_pull, hold_max):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(sma_len).mean()
    sma_prev = sma.shift(sma_len)

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(look).std()

    roll_max = close.rolling(look).max()
    pullback = roll_max - close
    pull_threshold = k_pull * vol

    trend_ok = (close > sma) & (sma > sma_prev)
    pullback_ok = pullback > pull_threshold
    not_breakdown = close > low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["vol"] = vol
    out["roll_max"] = roll_max
    out["pullback"] = pullback
    out["pull_threshold"] = pull_threshold
    out["trend_ok"] = trend_ok.astype(float)
    out["pullback_ok"] = pullback_ok.astype(float)
    out["not_breakdown"] = not_breakdown.astype(float)
    return out


def generate_signals(df, sma_len, look, k_pull, hold_max):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(sma_len).mean()
    sma_prev = sma.shift(sma_len)

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(look).std()

    roll_max = close.rolling(look).max()
    pullback = roll_max - close
    pull_threshold = k_pull * vol

    trend_ok = (close > sma) & (sma > sma_prev)
    pullback_ok = pullback > pull_threshold
    not_breakdown = close > low.shift(1)

    entries_raw = trend_ok & pullback_ok & not_breakdown
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_roll_max = np.nan
    sma_vals = sma.values
    close_vals = close.values
    roll_max_vals = roll_max.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                entry_roll_max = roll_max_vals[i]
        else:
            bars_held += 1
            exit_now = False
            if not np.isnan(close_vals[i]):
                if not np.isnan(entry_roll_max) and close_vals[i] >= entry_roll_max:
                    exit_now = True
                elif not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                    exit_now = True
            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_roll_max = np.nan

    return entries, exits
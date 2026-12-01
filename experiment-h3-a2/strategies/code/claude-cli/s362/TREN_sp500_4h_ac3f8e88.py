import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (80, 300, "int"),
    "pull_len": (5, 30, "int"),
    "struct_buffer": (0.0, 0.05, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_len, pull_len, struct_buffer, hold_max):
    close = df["close"]
    low = df["low"]

    trend_sma = close.rolling(trend_len).mean()
    half = max(int(trend_len // 2), 1)
    trend_sma_prev = trend_sma.shift(half)

    pull_sma = close.rolling(pull_len).mean()
    rolling_low_pull = low.rolling(pull_len).min()

    rolling_low_trend_prev = low.shift(1).rolling(trend_len).min()
    struct_level = rolling_low_trend_prev * (1 + struct_buffer)

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["trend_sma_prev"] = trend_sma_prev
    out["pull_sma"] = pull_sma
    out["rolling_low_pull"] = rolling_low_pull
    out["struct_level"] = struct_level
    out["close"] = close
    out["low"] = low
    return out


def generate_signals(df, trend_len, pull_len, struct_buffer, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, trend_len, pull_len, struct_buffer, hold_max)

    uptrend = (close > ind["trend_sma"]) & (ind["trend_sma"] > ind["trend_sma_prev"])
    pullback = (close < ind["pull_sma"]) & (low <= ind["rolling_low_pull"])
    struct_intact = close > ind["struct_level"]

    entry_cond = uptrend & pullback & struct_intact
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pull_sma_vals = ind["pull_sma"].to_numpy()
    close_vals = close.to_numpy()
    entry_vals = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    entry_low = np.nan

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low.iloc[i]
        else:
            bars_held = i - entry_idx
            cond_revert = (not np.isnan(pull_sma_vals[i])) and (close_vals[i] > pull_sma_vals[i])
            cond_time = bars_held >= hold_max
            cond_break = close_vals[i] < entry_low

            if cond_revert or cond_time or cond_break:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan

    return entries, exits
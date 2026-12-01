import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c": (1.0, 3.0, "float"),
    "j": (5, 9, "int"),
    "h": (6, 7, "int"),
}


def _session_hour(index):
    return pd.Series(index.hour, index=index)


def indicators(df, c, j, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=100, min_periods=100).mean()

    close_j_ago = close.shift(j)
    threshold = close_j_ago - c * atr

    hour = _session_hour(df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_j_ago"] = close_j_ago
    out["threshold"] = threshold
    out["hour"] = hour
    out["concession_gap"] = close_j_ago - close
    return out


def generate_signals(df, c, j, h):
    ind = indicators(df, c, j, h)

    close = df["close"]
    low = df["low"]
    hour = ind["hour"]
    threshold = ind["threshold"]
    close_j_ago = ind["close_j_ago"]

    is_decision_bar = (hour == 16)

    raw_entry = is_decision_bar & (close <= threshold) & threshold.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_level = np.nan
    entry_low = np.nan

    idx = df.index

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_level = close_j_ago.iloc[i]
                entry_low = low.iloc[i]
        else:
            bars_held = i - entry_idx
            cur_hour = hour.iloc[i]
            cur_close = close.iloc[i]

            exit_now = False

            # (a) recovery of pre-concession level
            if not np.isnan(entry_level) and cur_close >= entry_level:
                exit_now = True

            # (b) structural stop: close below entry bar low
            if not np.isnan(entry_low) and cur_close < entry_low:
                exit_now = True

            # time-based exit after h bars
            if bars_held >= h:
                exit_now = True

            # forced exit at the broker's 23:00 bar of the same day
            if cur_hour == 23:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_level = np.nan
                entry_low = np.nan

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (20, 60, "int"),
    "th": (0.5, 1.2, "float"),
    "dmin": (0.6, 1.4, "float"),
    "tgt": (2.0, 4.0, "float"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def indicators(df, w, dmin, th, tgt):
    atr = _atr14(df)
    close = df["close"]
    high = df["high"]

    drift = (close - close.shift(w)) / atr
    drift_atr = drift

    recent_high = high.shift(1).rolling(window=6, min_periods=6).max()
    pullback_atr = (recent_high - close) / atr

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["drift_atr"] = drift_atr
    out["recent_high6"] = recent_high
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, w, dmin, th, tgt):
    ind = indicators(df, w, dmin, th, tgt)
    atr = ind["atr14"]
    close = df["close"]

    valid = atr.notna() & ind["drift_atr"].notna() & ind["pullback_atr"].notna()

    cond_drift = ind["drift_atr"] >= th
    cond_pullback = ind["pullback_atr"] >= dmin
    raw_signal = valid & cond_drift & cond_pullback

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = (df.index.hour == 0) & (df.index.minute == 0)

    in_position = False
    entry_idx = None
    entry_close = None
    entry_atr = None
    pending_entry = False

    for i in range(n):
        if not in_position:
            if pending_entry:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_close = close.iloc[i]
                entry_atr = atr.iloc[i]
                pending_entry = False
                continue

            if raw_signal.iloc[i]:
                if is_midnight[i]:
                    pending_entry = True
                else:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_close = close.iloc[i]
                    entry_atr = atr.iloc[i]
        else:
            bars_elapsed = i - entry_idx
            take_profit = close.iloc[i] >= entry_close + tgt * entry_atr
            stop_loss = close.iloc[i] <= entry_close - 2.0 * entry_atr
            time_stop = bars_elapsed >= w

            exit_condition = take_profit or stop_loss or time_stop

            if exit_condition:
                if is_midnight[i]:
                    continue
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = None
                    entry_close = None
                    entry_atr = None

    return entries, exits
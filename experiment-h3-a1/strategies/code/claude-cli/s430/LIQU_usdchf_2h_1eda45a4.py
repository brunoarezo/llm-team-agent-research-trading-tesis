import pandas as pd
import numpy as np

PARAM_SPACE = {
    "low_len": (20, 130, "int"),
    "ext_atr": (0.5, 3.0, "float"),
    "ma_len": (30, 220, "int"),
    "hold_bars": (8, 60, "int"),
}


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, low_len, ext_atr, ma_len, hold_bars):
    close = df["close"]
    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    atr14 = _atr(df, 14)
    rolling_min_close = close.rolling(low_len, min_periods=low_len).min()
    tail_confirmed = (close == rolling_min_close).astype(float)
    extension = sma - close
    extension_threshold = ext_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr14"] = atr14
    out["rolling_min_close"] = rolling_min_close
    out["tail_confirmed"] = tail_confirmed
    out["extension"] = extension
    out["extension_threshold"] = extension_threshold
    return out


def generate_signals(df, low_len, ext_atr, ma_len, hold_bars):
    ind = indicators(df, low_len, ext_atr, ma_len, hold_bars)
    close = df["close"]

    tail_confirmed = ind["tail_confirmed"] > 0.5
    extended = ind["extension"] > ind["extension_threshold"]
    valid = ind["sma"].notna() & ind["atr14"].notna() & ind["rolling_min_close"].notna()

    entry_condition = tail_confirmed & extended & valid
    entry_signal = entry_condition.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            sma_val = ind["sma"].iloc[i]
            if pd.notna(sma_val) and close.iloc[i] >= sma_val:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
            elif bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits
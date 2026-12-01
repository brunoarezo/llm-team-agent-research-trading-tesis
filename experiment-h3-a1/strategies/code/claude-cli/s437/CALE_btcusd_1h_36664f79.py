import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "phase": (0, 2, "int"),
    "lookback": (3, 8, "int"),
    "drop_atr": (0.5, 1.5, "float"),
    "hold": (3, 8, "int"),
}


def _atr(df, period=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, phase, lookback, drop_atr, hold):
    atr = _atr(df, 24)
    atr_prev = atr.shift(1)

    ret_cum = df["close"] / df["close"].shift(lookback) - 1.0
    drop_level = -drop_atr * (atr_prev / df["close"].shift(1))

    hour = df.index.hour
    is_settlement = (hour % 8) == phase

    close_lookback = df["close"].shift(lookback)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["ret_cum"] = ret_cum
    out["drop_level"] = drop_level
    out["is_settlement"] = is_settlement.astype(float)
    out["close_lookback"] = close_lookback
    return out


def generate_signals(df, phase, lookback, drop_atr, hold):
    ind = indicators(df, phase, lookback, drop_atr, hold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_ok = (
        ind["is_settlement"].astype(bool)
        & (ind["ret_cum"] <= ind["drop_level"])
        & ind["atr_prev"].notna()
        & ind["ret_cum"].notna()
    )

    close = df["close"].values
    close_lookback = ind["close_lookback"].values
    entry_ok_arr = entry_ok.values

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not math.isnan(recovery_level)) and close[i] >= recovery_level
            if bars_held >= hold or recovered:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan
            continue

        if entry_ok_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            recovery_level = close_lookback[i]

    return entries, exits
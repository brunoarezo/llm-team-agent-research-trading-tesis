import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 21, "int"),
    "ma_n": (10, 80, "int"),
    "atr_n": (5, 30, "int"),
    "mult_vol": (0.5, 2.5, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, hora_entrada, ma_n, atr_n, mult_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)

    above_sma = close > sma
    vol_ok = tr < (mult_vol * atr)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["true_range"] = tr
    out["atr"] = atr
    out["hour"] = hour
    out["is_entry_hour"] = is_entry_hour
    out["above_sma"] = above_sma
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df, hora_entrada, ma_n, atr_n, mult_vol, hold_bars):
    ind = indicators(df, hora_entrada, ma_n, atr_n, mult_vol, hold_bars)

    close = df["close"]

    entry_condition = (
        ind["is_entry_hour"]
        & ind["above_sma"]
        & ind["vol_ok"]
        & ind["sma"].notna()
        & ind["atr"].notna()
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    below_sma = (close < ind["sma"]).fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())

    exit_positions = set()
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_positions.add(target)
        else:
            exit_positions.add(n - 1)

    if exit_positions:
        exits.iloc[list(exit_positions)] = True

    exits = exits | below_sma

    exits = exits & ~entries

    return entries, exits
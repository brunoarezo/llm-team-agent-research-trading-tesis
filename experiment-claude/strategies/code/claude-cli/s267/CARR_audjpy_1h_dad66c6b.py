import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),
    "ma_n": (10, 60, "int"),
    "atr_mult": (0.8, 3.0, "float"),
    "hold_bars": (6, 16, "int"),
}


def indicators(df, hora_entrada, ma_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    is_rollover_hour = pd.Series(df.index.hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["true_range"] = tr
    out["atr20"] = atr20
    out["is_rollover_hour"] = is_rollover_hour
    out["dist_close_ma"] = close - ma
    return out


def generate_signals(df, hora_entrada, ma_n, atr_mult, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_entrada, ma_n, atr_mult, hold_bars)

    ma = ind["ma"]
    tr = ind["true_range"]
    atr20 = ind["atr20"]
    is_rollover_hour = ind["is_rollover_hour"]

    valid = ma.notna() & atr20.notna()

    trend_ok = close > ma
    panic_ok = tr <= (atr_mult * atr20)

    entries = is_rollover_hour & trend_ok & panic_ok & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits
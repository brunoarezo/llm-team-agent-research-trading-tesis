import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 23, "int"),
    "n_ma": (5, 50, "int"),
    "hold_bars": (5, 30, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def indicators(df, hora_entrada, n_ma, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=24, min_periods=24).mean()

    is_entry_slot = pd.Series(
        (df.index.dayofweek == 2) & (df.index.hour == hora_entrada),
        index=df.index,
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["dist_to_ma"] = close - ma
    out["is_entry_slot"] = is_entry_slot
    return out


def generate_signals(df, hora_entrada, n_ma, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, n_ma, hold_bars, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    ma = ind["ma"].values
    atr = ind["atr"].values
    is_entry_slot = ind["is_entry_slot"].values

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            stop_hit = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                stop_hit = close[i] <= entry_price - stop_atr * entry_atr

            if bars_in_pos >= hold_bars or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_in_pos = 0
            continue

        if is_entry_slot[i] and not np.isnan(ma[i]) and not np.isnan(atr[i]):
            if close[i] < ma[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_in_pos = 0

    return entries, exits
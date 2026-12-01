import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_min": (0.2, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, drop_min, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_anchor_bar = (weekday == 4) & (hour == 16)
    anchor_price = close.where(is_anchor_bar).ffill()

    in_window = ((weekday == 4) & (hour >= 20)) | (weekday == 5) | (weekday == 6)

    dislocation = anchor_price - close
    dislocation_atr = dislocation / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["anchor_price"] = anchor_price
    out["dislocation"] = dislocation
    out["dislocation_atr"] = dislocation_atr
    out["weekday"] = weekday
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, drop_min, atr_n, hold_max):
    ind = indicators(df, drop_min, atr_n, hold_max)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    anchor_price = ind["anchor_price"].to_numpy()
    weekday = ind["weekday"].to_numpy()
    in_window = ind["in_window"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if weekday[i] == 0:
                exit_now = True
            elif not np.isnan(anchor_price[i]) and close[i] >= anchor_price[i]:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if in_window[i] and not np.isnan(anchor_price[i]) and not np.isnan(atr[i]):
                if (anchor_price[i] - close[i]) > drop_min * atr[i]:
                    entries[i] = True
                    in_position = True
                    bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
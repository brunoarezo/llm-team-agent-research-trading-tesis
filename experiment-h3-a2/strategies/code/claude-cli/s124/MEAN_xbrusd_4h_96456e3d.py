import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "d_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, n, d_in, hold_max, stop_atr):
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

    atr = tr.rolling(n, min_periods=n).mean()
    media = close.rolling(n, min_periods=n).mean()
    d = (close - media) / atr

    return pd.DataFrame(
        {
            "media": media,
            "atr": atr,
            "d": d,
        },
        index=df.index,
    )


def generate_signals(df, n, d_in, hold_max, stop_atr):
    ind = indicators(df, n, d_in, hold_max, stop_atr)
    close = df["close"].values
    media = ind["media"].values
    atr = ind["atr"].values
    d = ind["d"].values
    d_prev = ind["d"].shift(1).values

    raw_entry = (d <= -d_in) & (d_prev > -d_in)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    for i in range(n_bars):
        if not in_position:
            if raw_entry[i] and not np.isnan(atr[i]) and not np.isnan(media[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_signal = False

            if close[i] >= media[i]:
                exit_signal = True
            elif bars_in_pos >= hold_max:
                exit_signal = True
            elif not np.isnan(entry_atr) and close[i] <= entry_price - stop_atr * entry_atr:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0

    return entries, exits
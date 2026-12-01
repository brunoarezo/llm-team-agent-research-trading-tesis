import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k, atr_n, vol_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = sma - k * std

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
    atr_mean = atr.rolling(vol_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["atr"] = atr
    out["atr_mean"] = atr_mean
    out["close_below_band"] = close < lower_band
    out["range_not_expansive"] = atr < atr_mean
    return out


def generate_signals(df, ma_n, k, atr_n, vol_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k, atr_n, vol_n, hold_max)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    atr = ind["atr"]
    atr_mean = ind["atr_mean"]

    # Evaluamos sobre la barra cerrada anterior (shift(1)) para no usar
    # información de la barra actual todavía en formación.
    prev_close_below_band = (close.shift(1) < lower_band.shift(1))
    prev_range_not_expansive = (atr.shift(1) < atr_mean.shift(1))

    raw_entry = prev_close_below_band & prev_range_not_expansive
    raw_entry = raw_entry.fillna(False)

    revert_exit = (close >= sma).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    raw_entry_vals = raw_entry.to_numpy()
    revert_exit_vals = revert_exit.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if revert_exit_vals[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
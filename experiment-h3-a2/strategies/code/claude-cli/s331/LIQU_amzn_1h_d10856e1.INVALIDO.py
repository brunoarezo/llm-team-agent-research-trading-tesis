import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "k_drop": (0.75, 3.5, "float"),
    "frac_recovery": (0.2, 0.8, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, k_drop, frac_recovery, vol_mult, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, atr_len)
    atr_rel = atr / close.shift(1)

    bar_return = (close / open_) - 1.0

    rng = (high - low)
    recovery = (close - low) / rng.replace(0, np.nan)

    vol_ma = volume.rolling(20, min_periods=20).mean()
    vol_ratio = volume / vol_ma

    drop_threshold = -k_drop * atr_rel

    out = pd.DataFrame(index=df.index)
    out["atr_rel"] = atr_rel
    out["bar_return"] = bar_return
    out["recovery"] = recovery
    out["vol_ratio"] = vol_ratio
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, atr_len, k_drop, frac_recovery, vol_mult, hold_max):
    ind = indicators(df, atr_len, k_drop, frac_recovery, vol_mult, hold_max)

    capitulation = (
        (ind["bar_return"] < ind["drop_threshold"])
        & (ind["recovery"] >= frac_recovery)
        & (ind["vol_ratio"] > vol_mult)
    )
    capitulation = capitulation.fillna(False)

    # Entrada en la apertura de la barra siguiente a la señal.
    entries = capitulation.shift(1).fillna(False)

    entry_high = df["high"].where(capitulation).shift(1).ffill()

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    entry_high_arr = entry_high.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_arr[i] > target_high or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                target_high = np.nan

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            target_high = entry_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
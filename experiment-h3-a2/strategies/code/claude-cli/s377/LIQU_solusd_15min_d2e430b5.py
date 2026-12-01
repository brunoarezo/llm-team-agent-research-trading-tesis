import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (4, 20, "int"),
    "atr_period": (7, 28, "int"),
    "k": (0.8, 3.5, "float"),
    "vwap_bars": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, drop_bars, atr_period, k, vwap_bars, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_pct = atr / close

    ret_n = (close / close.shift(drop_bars)) - 1

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng  # 0 = cierre en mínimo, 1 = cierre en máximo

    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * volume
    rolling_vwap = (
        tp_vol.rolling(window=vwap_bars, min_periods=vwap_bars).sum()
        / volume.rolling(window=vwap_bars, min_periods=vwap_bars).sum()
    )

    drop_threshold = -k * atr_pct

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["ret_n"] = ret_n
    out["close_pos"] = close_pos
    out["rolling_vwap"] = rolling_vwap
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, drop_bars, atr_period, k, vwap_bars, hold_max):
    close = df["close"]
    ind = indicators(df, drop_bars, atr_period, k, vwap_bars, hold_max)

    capitulation = ind["ret_n"] < ind["drop_threshold"]
    close_in_lower_third = ind["close_pos"] <= (1.0 / 3.0)

    valid = ind["ret_n"].notna() & ind["drop_threshold"].notna() & ind["close_pos"].notna()

    entries = capitulation & close_in_lower_third & valid
    entries = entries.fillna(False)

    exit_vwap = (close > ind["rolling_vwap"]) & ind["rolling_vwap"].notna()
    exit_vwap = exit_vwap.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.to_numpy()
    exit_vwap_arr = exit_vwap.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_vwap_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
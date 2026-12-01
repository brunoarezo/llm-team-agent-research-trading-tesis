import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "pct": (0.80, 0.98, "float"),
    "d": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, n, pct, d, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    vol_threshold = volume.rolling(n, min_periods=n).quantile(pct)
    ret_std = ret.rolling(n, min_periods=n).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["volume"] = volume
    out["vol_threshold"] = vol_threshold
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["close_pos"] = close_pos
    out["atr"] = atr
    return out


def generate_signals(df, n, pct, d, stop_atr):
    ind = indicators(df, n, pct, d, stop_atr)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    volume_spike = ind["volume"] > ind["vol_threshold"]
    sharp_drop = ind["ret"] < (-d * ind["ret_std"])
    lower_third = ind["close_pos"] < (1.0 / 3.0)

    raw_entry = volume_spike & sharp_drop & lower_third
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    max_bars = 4 * n  # ventana de salida por tiempo, ligada a la misma escala que n

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            stop_level = entry_low - stop_atr * entry_atr
            hit_target = close_vals[i] > entry_high
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            hit_time = bars_in_pos >= max_bars

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
        else:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
                bars_in_pos = 0

    return entries, exits
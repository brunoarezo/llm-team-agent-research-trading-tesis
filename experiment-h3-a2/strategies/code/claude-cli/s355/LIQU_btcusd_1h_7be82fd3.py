import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.5, 4.0, "float"),
    "vol_mult": (1.5, 4.0, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, range_mult, vol_mult, close_pos, hold_max, stop_atr):
    bar_range = df["high"] - df["low"]
    volume = df["volume"]

    range_prev = bar_range.shift(1)
    vol_prev = volume.shift(1)

    median_range_100 = range_prev.rolling(100, min_periods=100).median()
    median_vol_100 = vol_prev.rolling(100, min_periods=100).median()

    range_ratio = bar_range / median_range_100
    vol_ratio = volume / median_vol_100

    denom = bar_range.replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / denom

    atr20 = _atr(df, 20)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["volume"] = volume
    out["median_range_100"] = median_range_100
    out["median_vol_100"] = median_vol_100
    out["range_ratio"] = range_ratio
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["atr20"] = atr20
    return out


def generate_signals(df, range_mult, vol_mult, close_pos, hold_max, stop_atr):
    ind = indicators(df, range_mult, vol_mult, close_pos, hold_max, stop_atr)

    cond_range = ind["range_ratio"] > range_mult
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_close = ind["close_pos_in_range"] < close_pos

    raw_entry = (cond_range & cond_vol & cond_close).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    atr = ind["atr20"].values
    raw = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if raw[i]:
                # Entry signal fires on this closed bar; position opens.
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high[i]
                entry_low = low[i]
                atr_val = atr[i]
                if np.isnan(atr_val):
                    atr_val = 0.0
                stop_level = entry_low - stop_atr * atr_val
        else:
            bars_held = i - entry_idx
            exit_now = False
            if close[i] > entry_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif close[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                stop_level = np.nan

    return entries, exits
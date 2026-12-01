import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (1, 6, "int"),
    "drop_atr_mult": (0.5, 3.5, "float"),
    "close_pos_max": (0.1, 0.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, lookback_bars, drop_atr_mult, close_pos_max, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(50, min_periods=50).mean()

    cum_drop = close - close.shift(lookback_bars)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng
    close_pos = close_pos.fillna(1.0)

    vol_median = volume.rolling(50, min_periods=50).median()

    mid_range = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_drop"] = cum_drop
    out["drop_threshold"] = -drop_atr_mult * atr
    out["close_pos"] = close_pos
    out["vol_median"] = vol_median
    out["vol_ratio"] = volume / vol_median
    out["mid_range"] = mid_range
    return out


def generate_signals(df, lookback_bars, drop_atr_mult, close_pos_max, vol_mult, hold_bars):
    ind = indicators(
        df,
        lookback_bars=lookback_bars,
        drop_atr_mult=drop_atr_mult,
        close_pos_max=close_pos_max,
        vol_mult=vol_mult,
        hold_bars=hold_bars,
    )

    close = df["close"]

    cond_drop = ind["cum_drop"] < ind["drop_threshold"]
    cond_close_pos = ind["close_pos"] <= close_pos_max
    cond_vol = ind["vol_ratio"] >= vol_mult

    raw_entry = cond_drop & cond_close_pos & cond_vol
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan

    close_vals = close.values
    mid_vals = ind["mid_range"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_mid = mid_vals[i]
        else:
            bars_held = i - entry_idx
            exit_now = False
            if not np.isnan(entry_mid) and close_vals[i] > entry_mid:
                exit_now = True
            if bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_mid = np.nan

    return entries, exits
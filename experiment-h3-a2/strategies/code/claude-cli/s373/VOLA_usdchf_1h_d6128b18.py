import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_corto": (3, 12, "int"),
    "vol_largo": (15, 60, "int"),
    "vol_mult": (1.2, 2.5, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, vol_corto, vol_largo, vol_mult, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    vol_short = log_ret.rolling(vol_corto).std()
    vol_long = log_ret.rolling(vol_largo).std()

    ratio = vol_short / vol_long.replace(0, np.nan)

    ma_long = close.rolling(vol_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["ratio"] = ratio
    out["ma_long"] = ma_long
    out["atr14"] = atr14
    out["vol_mult_level"] = vol_mult
    return out


def generate_signals(df, vol_corto, vol_largo, vol_mult, hold_max, stop_atr):
    close = df["close"]
    ind = indicators(df, vol_corto, vol_largo, vol_mult, hold_max, stop_atr)

    ratio = ind["ratio"]
    ma_long = ind["ma_long"]
    atr14 = ind["atr14"]

    ratio_shift = ratio.shift(1)
    close_shift = close.shift(1)
    ma_shift = ma_long.shift(1)

    expanded_recent = (
        (ratio_shift.shift(1) > vol_mult)
        | (ratio_shift.shift(2) > vol_mult)
        | (ratio_shift.shift(3) > vol_mult)
    )
    contraction_now = ratio_shift <= vol_mult
    below_ma = close_shift < ma_shift

    entries = expanded_recent & contraction_now & below_ma
    entries = entries.fillna(False)

    exit_ma = close > ma_long

    n = len(df)
    exit_time = pd.Series(False, index=df.index)
    bars_held = pd.Series(np.arange(n), index=df.index)

    exits_combined = exit_ma.copy()

    entry_price = close.where(entries).ffill()
    stop_level = entry_price - stop_atr * atr14.where(entries).ffill()
    exit_stop = close < stop_level

    entry_bar_idx = pd.Series(np.where(entries.values, np.arange(n), np.nan), index=df.index)
    entry_bar_idx = entry_bar_idx.ffill()
    bars_since_entry = pd.Series(np.arange(n), index=df.index) - entry_bar_idx
    exit_hold = bars_since_entry >= hold_max

    exits = (exit_ma | exit_stop.fillna(False) | exit_hold.fillna(False))
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
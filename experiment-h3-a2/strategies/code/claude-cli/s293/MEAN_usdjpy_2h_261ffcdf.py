import pandas as pd
import numpy as np

PARAM_SPACE = {
    "low_n": (5, 40, "int"),
    "vol_n": (10, 60, "int"),
    "vol_ratio": (0.4, 0.95, "float"),
    "exit_n": (5, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, low_n, vol_n, vol_ratio, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)
    atr20 = tr.rolling(20, min_periods=20).mean()

    rolling_min_close_excl = close.shift(1).rolling(low_n, min_periods=low_n).min()
    new_low = close < rolling_min_close_excl

    vol_mean = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_contraction_ratio = volume / vol_mean

    tr_mean = tr.rolling(vol_n, min_periods=vol_n).mean()
    tr_ratio = tr / tr_mean

    exit_level = close.shift(1).rolling(exit_n, min_periods=exit_n).max()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr20"] = atr20
    out["rolling_min_close_excl"] = rolling_min_close_excl
    out["new_low"] = new_low.astype(float)
    out["vol_mean"] = vol_mean
    out["vol_contraction_ratio"] = vol_contraction_ratio
    out["tr_mean"] = tr_mean
    out["tr_ratio"] = tr_ratio
    out["exit_level"] = exit_level
    return out


def generate_signals(df, low_n, vol_n, vol_ratio, exit_n, hold_max):
    close = df["close"]
    ind = indicators(df, low_n, vol_n, vol_ratio, exit_n, hold_max)

    cond_new_low = ind["new_low"] > 0.5
    cond_vol_contraction = ind["vol_contraction_ratio"] < vol_ratio
    cond_narrow_range = ind["tr_ratio"] < 1.0

    entry_signal = cond_new_low & cond_vol_contraction & cond_narrow_range
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan
    exit_level_at_entry = np.nan

    close_vals = close.values
    entry_level_vals = ind["exit_level"].values
    atr_vals = ind["atr20"].values
    entry_sig_vals = entry_signal.values

    stop_atr = 2.0

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_vals[i] > exit_level_at_entry
            hit_time = bars_held >= hold_max
            hit_stop = close_vals[i] < stop_level

            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        if i >= 1 and entry_sig_vals[i - 1]:
            prev_atr = atr_vals[i - 1]
            prev_exit_level = entry_level_vals[i - 1]
            if not np.isnan(prev_atr) and not np.isnan(prev_exit_level):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                stop_level = entry_price - stop_atr * prev_atr
                exit_level_at_entry = prev_exit_level

    return entries, exits
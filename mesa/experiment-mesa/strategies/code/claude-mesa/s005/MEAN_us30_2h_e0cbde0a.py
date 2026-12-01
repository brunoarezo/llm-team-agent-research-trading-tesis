import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_mult": (2.0, 8.0, "float"),
    "target_atr": (1.0, 4.5, "float"),
    "hold_max": (8, 50, "int"),
    "vol_mult": (1.0, 2.5, "float"),
}

_KS = (10, 14, 20, 28)


def _true_range(sub):
    high = sub["high"]
    low = sub["low"]
    prev_close = sub["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr


def _atr20(sub):
    return _true_range(sub).rolling(20).mean()


def _subseries(df):
    mask = df.index.hour != 0
    return df.loc[mask]


def indicators(df, drop_mult, target_atr, hold_max, vol_mult):
    sub = _subseries(df)
    atr_sub = _atr20(sub)
    close_s = sub["close"]
    vol_s = sub["volume"]

    vol_median = vol_s.shift(1).rolling(60).median()
    vol_ratio = vol_s / vol_median

    drop_ratios = []
    for k in _KS:
        prev_close = close_s.shift(k)
        prev_atr = atr_sub.shift(k)
        ratio = (close_s - prev_close) / prev_atr
        drop_ratios.append(ratio)
    min_drop_ratio = pd.concat(drop_ratios, axis=1).min(axis=1)

    out = pd.DataFrame(index=df.index)
    out["atr_prev_window"] = atr_sub.reindex(df.index)
    out["volume_ratio"] = vol_ratio.reindex(df.index)
    out["min_drop_ratio"] = min_drop_ratio.reindex(df.index)
    return out


def generate_signals(df, drop_mult, target_atr, hold_max, vol_mult):
    sub = _subseries(df)
    n = len(sub)

    atr_sub = _atr20(sub)
    close_sub = sub["close"]
    vol_sub = sub["volume"]

    vol_median = vol_sub.shift(1).rolling(60).median()
    vol_signal = (vol_sub >= vol_mult * vol_median) & vol_median.notna()

    drop_signal = pd.Series(False, index=sub.index)
    for k in _KS:
        prev_close = close_sub.shift(k)
        prev_atr = atr_sub.shift(k)
        cond = (close_sub - prev_close) <= (-drop_mult * prev_atr)
        cond = cond & prev_close.notna() & prev_atr.notna()
        drop_signal = drop_signal | cond

    raw_entry = (drop_signal & vol_signal & atr_sub.notna()).to_numpy()

    close_arr = close_sub.to_numpy()
    atr_arr = atr_sub.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            price = close_arr[i]
            hit_target = price >= entry_price + target_atr * entry_atr
            hit_stop = price <= entry_price - 2.0 * entry_atr
            hit_hold = bars_held >= hold_max
            if hit_target or hit_stop or hit_hold:
                exits_arr[i] = True
                in_pos = False
        else:
            if raw_entry[i]:
                entries_arr[i] = True
                in_pos = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_held = 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.loc[sub.index[entries_arr]] = True
    exits.loc[sub.index[exits_arr]] = True

    return entries, exits
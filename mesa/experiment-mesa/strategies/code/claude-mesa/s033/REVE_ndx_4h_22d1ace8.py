import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (12, 24, "int"),
    "sl_max": (0.46, 0.70, "float"),
}

_MAG_MULT = 1.6
_TGT_MULT = 2.0
_STOP_MULT = 3.0
_HOLD_BARS = 13
_ATR_N = 20
_MIN_VALID = 8


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, n, sl_max):
    tr = _true_range(df)
    atr20 = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    close = df["close"]
    close_n_ago = close.shift(n)
    magnitude = close - close_n_ago

    log_tr = np.log(tr.where(tr > 0))
    valid_count = log_tr.rolling(n, min_periods=1).count()
    sl = log_tr.rolling(n, min_periods=1).std(ddof=1)
    sl = sl.where(valid_count >= _MIN_VALID)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr20"] = atr20
    out["magnitude"] = magnitude
    out["sl"] = sl
    out["valid_count"] = valid_count
    out["mag_threshold"] = -_MAG_MULT * atr20
    return out


def generate_signals(df, n, sl_max):
    ind = indicators(df, n, sl_max)

    close = df["close"]
    atr20 = ind["atr20"]
    magnitude = ind["magnitude"]
    sl = ind["sl"]

    mag_ok = magnitude <= (-_MAG_MULT * atr20)
    texture_ok = sl <= sl_max

    raw_entry = mag_ok & texture_ok & atr20.notna() & sl.notna()

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    atr_vals = atr20.values
    raw_entry_vals = raw_entry.values

    for i in range(n_bars):
        if in_position:
            bars_since = i - entry_idx
            price = close_vals[i]
            stop_level = entry_price - _STOP_MULT * entry_atr
            target_level = entry_price + _TGT_MULT * entry_atr

            hit_time = bars_since >= _HOLD_BARS
            hit_stop = price <= stop_level
            hit_target = price >= target_level

            if hit_time or hit_stop or hit_target:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits
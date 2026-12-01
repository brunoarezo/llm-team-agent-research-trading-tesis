import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (6, 20, "int"),
    "k_obv": (0.1, 0.6, "float"),
    "tp_mult": (0.8, 2.5, "float"),
    "hold_max": (3, 12, "int"),
}


def _compute_obv_atr(df):
    close = df["close"]
    prev_close = close.shift(1)
    sign = np.sign(close - prev_close).fillna(0.0)
    signed_vol = sign * df["volume"]
    obv = signed_vol.cumsum()
    obv.iloc[0] = 0.0

    dobv = obv.diff()

    high = df["high"]
    low = df["low"]
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    return obv, dobv, atr14


def indicators(df, w, k_obv, tp_mult, hold_max):
    obv, dobv, atr14 = _compute_obv_atr(df)

    lo_prev = df["low"].shift(1).rolling(window=w, min_periods=w).min()
    obv_min_prev = obv.shift(1).rolling(window=w, min_periods=w).min()
    sd_w = dobv.shift(1).rolling(window=w, min_periods=w).std()

    obv_threshold = obv_min_prev + k_obv * sd_w

    out = pd.DataFrame(index=df.index)
    out["obv"] = obv
    out["dobv"] = dobv
    out["atr14"] = atr14
    out["lo_prev"] = lo_prev
    out["obv_min_prev"] = obv_min_prev
    out["sd_w"] = sd_w
    out["obv_threshold"] = obv_threshold
    out["new_channel_low"] = (df["low"] <= lo_prev).astype(float)
    out["obv_not_new_low"] = (obv >= obv_threshold).astype(float)

    return out


def generate_signals(df, w, k_obv, tp_mult, hold_max):
    ind = indicators(df, w, k_obv, tp_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    open_ = df["open"].values
    low = df["low"].values

    new_low = ind["new_channel_low"].values
    obv_ok = ind["obv_not_new_low"].values
    sd_w = ind["sd_w"].values
    atr14 = ind["atr14"].values

    valid_mask = (
        (new_low == 1.0)
        & (obv_ok == 1.0)
        & (sd_w > 0)
        & ~np.isnan(sd_w)
        & ~np.isnan(atr14)
    )

    in_position = False
    entry_idx = -1
    entry_price = 0.0
    entry_atr = 0.0

    for i in range(n):
        if not in_position:
            if valid_mask[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr14[i]
        else:
            bars_held = i - entry_idx
            target = entry_price + tp_mult * entry_atr
            stop = entry_price - 1.0 * entry_atr

            exit_now = False

            # Gap: open already below stop level -> exit at open (handled by exit flag,
            # execution price is decided downstream; we still only use past/current bar info)
            if open_[i] <= stop:
                exit_now = True
            elif close[i] >= target:
                exit_now = True
            elif close[i] <= stop:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits
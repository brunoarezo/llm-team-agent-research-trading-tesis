import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "wick_mult": (0.8, 3.0, "float"),
    "wick_frac_min": (0.3, 0.8, "float"),
    "hold_max": (3, 20, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, wick_mult, wick_frac_min, hold_max):
    atr = _atr(df, atr_n)

    body_low = pd.concat([df["open"], df["close"]], axis=1).min(axis=1)
    lower_wick = (body_low - df["low"]).clip(lower=0.0)

    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    wick_frac = (lower_wick / bar_range).fillna(0.0)

    wick_ratio = lower_wick / atr.replace(0.0, np.nan)
    wick_ratio = wick_ratio.fillna(0.0)

    wick_cond = (wick_ratio > wick_mult) & (wick_frac > wick_frac_min)

    wick_high = df["high"].where(wick_cond).ffill()
    wick_low = df["low"].where(wick_cond).ffill()

    sig_id = wick_cond.cumsum()
    bars_since = sig_id.groupby(sig_id).cumcount()
    bars_since = bars_since.where(sig_id > 0, other=0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["lower_wick"] = lower_wick
    out["wick_frac"] = wick_frac
    out["wick_ratio"] = wick_ratio
    out["wick_cond"] = wick_cond.astype(float)
    out["wick_high"] = wick_high
    out["wick_low"] = wick_low
    out["bars_since_wick"] = bars_since.astype(float)
    return out


def generate_signals(df, atr_n, wick_mult, wick_frac_min, hold_max):
    ind = indicators(df, atr_n, wick_mult, wick_frac_min, hold_max)

    wick_cond = ind["wick_cond"].astype(bool)
    wick_high = ind["wick_high"]
    wick_low = ind["wick_low"]

    confirm = df["close"] > df["close"].shift(1)

    entries = (wick_cond.shift(1).fillna(False)) & confirm
    entries = entries.fillna(False)

    time_out = ind["bars_since_wick"] >= hold_max

    exits = (df["close"] > wick_high) | (df["close"] < wick_low) | time_out
    exits = exits.fillna(False)

    entries = entries & wick_high.notna() & wick_low.notna()

    return entries, exits
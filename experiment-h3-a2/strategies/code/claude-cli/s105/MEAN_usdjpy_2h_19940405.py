import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (5, 30, "int"),
    "k_ret": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "calm_mult": (1.0, 2.5, "float"),
    "hold_max": (5, 60, "int"),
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


def indicators(df, n_bars, k_ret, atr_n, calm_mult, hold_max):
    close = df["close"]
    log_close = np.log(close)

    r = log_close - log_close.shift(n_bars)

    atr = _atr(df, atr_n)
    atr_pct = atr / close
    atr_past = atr.shift(n_bars)

    threshold = -k_ret * atr_pct
    calm = (atr <= calm_mult * atr_past).astype(float)
    raw_entry_condition = ((r < threshold) & (calm > 0.5)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["atr_past"] = atr_past
    out["threshold"] = threshold
    out["calm"] = calm
    out["raw_entry_condition"] = raw_entry_condition
    return out


def generate_signals(df, n_bars, k_ret, atr_n, calm_mult, hold_max):
    ind = indicators(df, n_bars, k_ret, atr_n, calm_mult, hold_max)
    close = df["close"]
    atr = ind["atr"]
    atr_pct = ind["atr_pct"]
    r = ind["r"]
    calm = ind["calm"] > 0.5

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    threshold = -k_ret * atr_pct
    raw_entry = (r < threshold) & calm
    valid = ~(r.isna() | atr.isna() | atr_pct.isna())

    in_position = False
    entry_idx = -1
    entry_atr = np.nan
    target_close = np.nan

    for i in range(n):
        if not in_position:
            if bool(valid.iloc[i]) and bool(raw_entry.iloc[i]):
                in_position = True
                entry_idx = i
                entry_close = close.iloc[i]
                entry_atr = atr.iloc[i]
                target_close = entry_close * (1.0 + k_ret * atr_pct.iloc[i] * 0.5)
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            atr_now = atr.iloc[i]

            recovered = close.iloc[i] >= target_close
            panic = (not math.isnan(atr_now)) and (not math.isnan(entry_atr)) and (
                atr_now > calm_mult * entry_atr
            )
            timed_out = bars_held >= hold_max

            if recovered or panic or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_atr = np.nan
                target_close = np.nan

    return entries, exits
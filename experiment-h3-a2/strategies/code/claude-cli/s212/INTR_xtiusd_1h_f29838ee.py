import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_horas": (24, 60, "int"),
    "shock_k": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
}


def _weekly_reset_mask(df, gap_horas):
    idx = df.index.to_series()
    delta_horas = idx.diff().dt.total_seconds() / 3600.0
    delta_horas.iloc[0] = np.nan
    return delta_horas > gap_horas


def indicators(df, gap_horas, shock_k, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / prev_close.replace(0, np.nan)
    atr_pct_closed = atr_pct.shift(1)

    reset_mask = _weekly_reset_mask(df, gap_horas)

    bar_return = (close / open_ - 1.0).abs()

    is_shock = bar_return > (shock_k * atr_pct_closed)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_closed"] = atr_pct_closed
    out["is_weekly_reset"] = reset_mask.astype(float)
    out["bar_abs_return"] = bar_return
    out["is_shock"] = is_shock.astype(float)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, gap_horas, shock_k, atr_n, hold_bars):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if n == 0:
        return entries, exits

    ind = indicators(df, gap_horas, shock_k, atr_n, hold_bars)
    reset_mask = ind["is_weekly_reset"].astype(bool)
    is_shock = ind["is_shock"].astype(bool)
    atr_valid = ind["atr_pct_closed"].notna()

    valid_entry = reset_mask & (~is_shock) & atr_valid

    positions = np.where(valid_entry.values)[0]

    for pos in positions:
        entries.iloc[pos] = True
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits
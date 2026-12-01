import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (60, 200, "int"),
    "P": (10, 40, "int"),
    "frac_in": (0.6, 0.95, "float"),
    "frac_out": (0.15, 0.55, "float"),
    "k_atr": (1.0, 3.5, "float"),
}

_ATR_PERIOD = 48


def indicators(df, L, P, frac_in, frac_out, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_l = close.ewm(span=L, adjust=False).mean()

    above = (close > ema_l).astype(float)
    count_above = above.rolling(window=P, min_periods=P).sum()
    frac_above = count_above / P

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    dist_atr = (ema_l - close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ema_l"] = ema_l
    out["frac_above"] = frac_above
    out["atr"] = atr
    out["dist_atr"] = dist_atr
    return out


def generate_signals(df, L, P, frac_in, frac_out, k_atr):
    ind = indicators(df, L, P, frac_in, frac_out, k_atr)

    frac_above = ind["frac_above"]
    dist_atr = ind["dist_atr"]

    entry_raw = frac_above >= frac_in
    exit_persist = frac_above < frac_out
    exit_atr = dist_atr > k_atr

    entries = entry_raw.fillna(False)
    exits = (exit_persist | exit_atr).fillna(False)

    entries = entries & ~exits

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
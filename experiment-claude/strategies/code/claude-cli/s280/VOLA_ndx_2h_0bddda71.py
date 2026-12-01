import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "vol_window": (50, 300, "int"),
    "atr_high_pct": (0.60, 0.90, "float"),
    "tick_vol_period": (5, 30, "int"),
    "max_hold": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_period, vol_window, atr_high_pct, tick_vol_period, max_hold):
    atr_period = int(atr_period)
    vol_window = int(vol_window)
    tick_vol_period = int(tick_vol_period)
    max_hold = int(max_hold)

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Percentil alto del ATR sobre ventana larga, usando solo datos pasados
    # (min_periods amplio para evitar arranques ruidosos).
    atr_pctile_high = atr.rolling(vol_window, min_periods=vol_window).quantile(atr_high_pct)
    atr_median = atr.rolling(vol_window, min_periods=vol_window).median()

    rng = df["high"] - df["low"]
    rng_prev = rng.shift(1)
    rng_contracting = rng < rng_prev

    tick_vol_mean = df["volume"].rolling(tick_vol_period, min_periods=tick_vol_period).mean()
    vol_below_mean = df["volume"] < tick_vol_mean

    long_ma = df["close"].rolling(vol_window, min_periods=vol_window).mean()
    close_above_long_ma = df["close"] > long_ma

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctile_high"] = atr_pctile_high
    out["atr_median"] = atr_median
    out["range"] = rng
    out["range_prev"] = rng_prev
    out["range_contracting"] = rng_contracting.astype(float)
    out["tick_vol_mean"] = tick_vol_mean
    out["vol_below_mean"] = vol_below_mean.astype(float)
    out["long_ma"] = long_ma
    out["close_above_long_ma"] = close_above_long_ma.astype(float)

    return out


def generate_signals(df, atr_period, vol_window, atr_high_pct, tick_vol_period, max_hold):
    atr_period = int(atr_period)
    vol_window = int(vol_window)
    tick_vol_period = int(tick_vol_period)
    max_hold = int(max_hold)

    ind = indicators(df, atr_period, vol_window, atr_high_pct, tick_vol_period, max_hold)

    valid = (
        ind["atr"].notna()
        & ind["atr_pctile_high"].notna()
        & ind["atr_median"].notna()
        & ind["range_prev"].notna()
        & ind["tick_vol_mean"].notna()
        & ind["long_ma"].notna()
    )

    atr_extended = ind["atr"] > ind["atr_pctile_high"]
    range_contracting = ind["range"] < ind["range_prev"]
    vol_contracting = df["volume"] < ind["tick_vol_mean"]
    trend_up = df["close"] > ind["long_ma"]

    entries = valid & atr_extended & range_contracting & vol_contracting & trend_up
    entries = entries.fillna(False)

    atr_normalized = ind["atr"] < ind["atr_median"]
    atr_normalized = atr_normalized.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if atr_normalized.iloc[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries.iloc[i]:
            in_position = True
            bars_held = 0

    return entries, exits
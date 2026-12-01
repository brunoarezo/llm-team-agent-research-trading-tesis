import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (50, 300, "int"),
    "vol_len": (10, 40, "int"),
    "vol_ref": (60, 250, "int"),
    "vol_mult": (1.2, 2.5, "float"),
}


def indicators(df, ma_len, vol_len, vol_ref, vol_mult):
    close = df["close"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_len, min_periods=vol_len).std()

    vol_median_ref = realized_vol.rolling(vol_ref, min_periods=vol_ref).median()

    vol_threshold = vol_median_ref * vol_mult

    contained_regime = realized_vol < vol_median_ref
    expanded_regime = realized_vol > vol_threshold

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_median_ref"] = vol_median_ref
    out["vol_threshold"] = vol_threshold
    out["contained_regime"] = contained_regime.astype(float)
    out["expanded_regime"] = expanded_regime.astype(float)
    out["above_sma"] = (close > sma).astype(float)

    return out


def generate_signals(df, ma_len, vol_len, vol_ref, vol_mult):
    close = df["close"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_len, min_periods=vol_len).std()

    vol_median_ref = realized_vol.rolling(vol_ref, min_periods=vol_ref).median()
    vol_threshold = vol_median_ref * vol_mult

    above_sma = close > sma
    vol_contained = realized_vol < vol_median_ref
    vol_expanded = realized_vol > vol_threshold

    valid = sma.notna() & realized_vol.notna() & vol_median_ref.notna()

    entries = (above_sma & vol_contained & valid).fillna(False)
    exits = ((~above_sma) | vol_expanded).fillna(False) & valid

    entries = entries.shift(1, fill_value=False)
    exits = exits.shift(1, fill_value=False)

    return entries, exits
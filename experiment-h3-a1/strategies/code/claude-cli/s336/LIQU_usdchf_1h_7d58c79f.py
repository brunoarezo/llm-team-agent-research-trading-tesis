import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "atr_len": (7, 30, "int"),
    "ext_mult": (1.0, 4.0, "float"),
    "rev_frac": (0.5, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, lookback, atr_len, ext_mult, rev_frac, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    atr = _atr(df, atr_len)
    sma_atr_len = close.rolling(atr_len, min_periods=atr_len).mean()

    rolling_low = low.rolling(lookback, min_periods=lookback).min()
    is_lowest = (low <= rolling_low) & rolling_low.notna()

    close_lag = close.shift(lookback)
    ext = (close_lag - close) / atr
    ext = ext.where(atr > 0)

    bar_range = (high - low).replace(0, np.nan)
    rev_pos = (close - low) / bar_range

    vol_median = volume.rolling(100, min_periods=100).median()
    vol_ok = volume > vol_median

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma_atr_len": sma_atr_len,
            "rolling_low": rolling_low,
            "is_lowest": is_lowest.astype(float),
            "ext": ext,
            "rev_pos": rev_pos,
            "vol_median": vol_median,
            "vol_ok": vol_ok.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, atr_len, ext_mult, rev_frac, hold_max):
    ind = indicators(df, lookback, atr_len, ext_mult, rev_frac, hold_max)
    close = df["close"]

    is_lowest = ind["is_lowest"] > 0.5
    ext_ok = ind["ext"] > ext_mult
    rev_ok = ind["rev_pos"] > rev_frac
    vol_ok = ind["vol_ok"] > 0.5

    entries = is_lowest & ext_ok & rev_ok & vol_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    sma = ind["sma_atr_len"]

    in_position = False
    entry_idx = -1
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            price_ok = pd.notna(sma.iloc[i]) and close.iloc[i] > sma.iloc[i]
            if price_ok or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                continue
        if not in_position and entries.iloc[i]:
            in_position = True
            entry_idx = i

    return entries, exits
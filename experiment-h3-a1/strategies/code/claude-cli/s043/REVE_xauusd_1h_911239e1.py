import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_n": (2, 8, "int"),
    "atr_n": (7, 30, "int"),
    "drop_k": (1.0, 4.0, "float"),
    "vol_cap": (1.5, 5.0, "float"),
    "hold_bars": (3, 24, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, drop_n, atr_n, drop_k, vol_cap, hold_bars):
    close = df["close"]
    low = df["low"]
    open_ = df["open"]

    atr = _atr(df, atr_n)

    # Caida en ATRs medida con barras cerradas: usa close[t-1] vs close[t-1-drop_n]
    close_prev = close.shift(1)
    close_ref = close.shift(1 + drop_n)
    atr_prev = atr.shift(1)
    drop_ratio = (close_prev - close_ref) / atr_prev

    low_holds = (low >= low.shift(1)).astype(float)
    bullish_close = (close > open_).astype(float)

    hour_utc = pd.Series(df.index.hour, index=df.index).astype(float)

    atr_median = atr.rolling(500, min_periods=atr_n).median()
    vol_ratio = atr / atr_median

    out = pd.DataFrame(
        {
            "atr": atr,
            "drop_ratio": drop_ratio,
            "low_holds": low_holds,
            "bullish_close": bullish_close,
            "hour_utc": hour_utc,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_n, atr_n, drop_k, vol_cap, hold_bars):
    close = df["close"]
    low = df["low"]
    open_ = df["open"]
    n = len(df)

    ind = indicators(df, drop_n, atr_n, drop_k, vol_cap, hold_bars)

    h_ini = 7.0
    h_fin = 16.0

    hour = ind["hour_utc"]
    in_session = (hour >= h_ini) & (hour <= h_fin)

    vol_ok = ind["vol_ratio"] <= vol_cap

    purge_confirmed = ind["drop_ratio"] < -drop_k
    low_holds = ind["low_holds"] >= 1.0
    bullish_close = ind["bullish_close"] >= 1.0

    entries_raw = (
        purge_confirmed
        & low_holds
        & bullish_close
        & in_session
        & vol_ok
    ).fillna(False)

    # Cierre de referencia previo al inicio de la purga: close[t-1-drop_n]
    close_before_purge = close.shift(1 + drop_n)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    ref_close = np.nan

    close_vals = close.values
    low_vals = low.values
    entries_raw_vals = entries_raw.values
    close_before_purge_vals = close_before_purge.values

    for t in range(n):
        if not in_position:
            if entries_raw_vals[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
                entry_low = low_vals[t]
                ref_close = close_before_purge_vals[t]
        else:
            bars_held = t - entry_idx
            exit_now = False

            if not math.isnan(ref_close) and close_vals[t] > ref_close:
                exit_now = True

            if bars_held >= hold_bars:
                exit_now = True

            if close_vals[t] < entry_low:
                exit_now = True

            if exit_now:
                exits.iloc[t] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                ref_close = np.nan

    return entries, exits
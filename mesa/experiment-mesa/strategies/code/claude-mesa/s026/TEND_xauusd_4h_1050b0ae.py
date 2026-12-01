import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (20, 250, "int"),
    "dip_min": (0.2, 1.5, "float"),
    "dip_w": (0.4, 2.0, "float"),
    "hold": (2, 16, "int"),
}


def _atr(df, n=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_ma, dip_min, dip_w, hold):
    close = df["close"]
    high = df["high"]

    sma = close.rolling(n_ma, min_periods=n_ma).mean()
    sma_prev6 = sma.shift(6)
    sma_rising = sma > sma_prev6

    atr14 = _atr(df, 14)

    hh20 = high.rolling(20, min_periods=20).max()

    dip = (hh20 - close) / atr14

    trend_ok = (close > sma) & sma_rising
    dip_ok = (dip >= dip_min) & (dip <= dip_min + dip_w)

    broken_level = hh20 - (dip_min + dip_w + 1.0) * atr14

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_rising": sma_rising.astype(float),
            "atr14": atr14,
            "hh20": hh20,
            "dip": dip,
            "trend_ok": trend_ok.astype(float),
            "dip_ok": dip_ok.astype(float),
            "broken_level": broken_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, dip_min, dip_w, hold):
    close = df["close"]
    high = df["high"]

    sma = close.rolling(n_ma, min_periods=n_ma).mean()
    sma_prev6 = sma.shift(6)
    sma_rising = sma > sma_prev6

    atr14 = _atr(df, 14)
    hh20 = high.rolling(20, min_periods=20).max()
    dip = (hh20 - close) / atr14

    trend_ok = (close > sma) & sma_rising
    dip_ok = (dip >= dip_min) & (dip <= dip_min + dip_w)

    raw_signal = (trend_ok & dip_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    hh_frozen = np.nan
    broken_frozen = np.nan

    raw_vals = raw_signal.values
    close_vals = close.values
    hh_vals = hh20.values
    atr_vals = atr14.values

    for t in range(n - 1):
        if not in_position:
            if raw_vals[t]:
                # entry executes at open of bar t+1 (handled by caller via entries flag on t+1)
                entries.iloc[t + 1] = True
                in_position = True
                entry_idx = t + 1
                hh_frozen = hh_vals[t]
                broken_frozen = hh_vals[t] - (dip_min + dip_w + 1.0) * atr_vals[t]
        else:
            bars_held = t - entry_idx
            level_reached = (not np.isnan(hh_frozen)) and close_vals[t] >= hh_frozen
            trend_broken = (not np.isnan(broken_frozen)) and close_vals[t] < broken_frozen
            hold_reached = bars_held >= hold

            if level_reached or trend_broken or hold_reached:
                if t + 1 < n:
                    exits.iloc[t + 1] = True
                in_position = False
                entry_idx = -1
                hh_frozen = np.nan
                broken_frozen = np.nan

    return entries, exits
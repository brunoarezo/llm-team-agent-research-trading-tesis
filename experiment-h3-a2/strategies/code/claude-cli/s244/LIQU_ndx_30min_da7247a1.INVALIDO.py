import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_k": (0.3, 3.0, "float"),
    "vol_pct": (0.80, 0.99, "float"),
    "recovery_frac": (0.4, 0.8, "float"),
    "hold_bars": (3, 20, "int"),
    "atr_period": (5, 30, "int"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, ret_k, vol_pct, recovery_frac, hold_bars, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, atr_period)
    bar_return = close - close.shift(1)
    return_threshold = -ret_k * atr

    vol_threshold = volume.rolling(200, min_periods=30).quantile(vol_pct)

    rng = (high - low).replace(0, np.nan)
    recovery_ratio = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["return_threshold"] = return_threshold
    out["volume"] = volume
    out["vol_threshold"] = vol_threshold
    out["recovery_ratio"] = recovery_ratio
    return out


def generate_signals(df, ret_k, vol_pct, recovery_frac, hold_bars, atr_period):
    ind = indicators(df, ret_k, vol_pct, recovery_frac, hold_bars, atr_period)

    cond_selloff = ind["bar_return"] < ind["return_threshold"]
    cond_volume = ind["volume"] > ind["vol_threshold"]
    cond_recovery = ind["recovery_ratio"] > recovery_frac

    raw_signal = (cond_selloff & cond_volume & cond_recovery).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    raw = raw_signal.values

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            exit_now = False
            if close[i] > entry_high:
                exit_now = True
            elif close[i] < entry_low:
                exit_now = True
            elif bars_since_entry >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_since_entry = 0
        else:
            if raw[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high[i]
                entry_low = low[i]
                bars_since_entry = 0

    return entries, exits
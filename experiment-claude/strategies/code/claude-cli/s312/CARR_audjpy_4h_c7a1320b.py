import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (30, 120, "int"),
    "atr_n": (7, 30, "int"),
    "vol_lookback": (30, 120, "int"),
    "hold_bars": (5, 40, "int"),
    "buffer_atr": (0.1, 0.6, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, ma_n, atr_n, vol_lookback, hold_bars, buffer_atr):
    close = df["close"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, atr_n)
    atr_median = atr.rolling(vol_lookback, min_periods=vol_lookback).median()
    rolling_low_atr_n = df["low"].rolling(atr_n, min_periods=atr_n).min()
    floor_level = rolling_low_atr_n + buffer_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["rolling_low_atr_n"] = rolling_low_atr_n
    out["floor_level"] = floor_level
    out["close"] = close
    out["above_sma"] = close > sma
    out["vol_contraction"] = atr < atr_median
    out["above_floor"] = close > floor_level

    return out


def generate_signals(df, ma_n, atr_n, vol_lookback, hold_bars, buffer_atr):
    ind = indicators(df, ma_n, atr_n, vol_lookback, hold_bars, buffer_atr)

    valid = ind["sma"].notna() & ind["atr"].notna() & ind["atr_median"].notna() & ind["floor_level"].notna()

    entries = valid & ind["above_sma"] & ind["vol_contraction"] & ind["above_floor"]
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = ind["close"].to_numpy()
    sma_vals = ind["sma"].to_numpy()

    for pos in entry_positions:
        horizon_pos = min(pos + hold_bars, n - 1)
        exit_pos = horizon_pos

        for j in range(pos + 1, horizon_pos + 1):
            sma_j = sma_vals[j]
            if not np.isnan(sma_j) and close_vals[j] < sma_j:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "lookback_hi": (10, 60, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 30, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, ma_long, lookback_hi, pullback_atr, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_high = high.rolling(lookback_hi, min_periods=lookback_hi).max()
    rolling_high_prev = rolling_high.shift(1)

    pullback_level = rolling_high_prev - pullback_atr * atr
    distance_to_high = rolling_high_prev - close

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["atr"] = atr
    out["rolling_high_prev"] = rolling_high_prev
    out["pullback_level"] = pullback_level
    out["distance_to_high"] = distance_to_high
    out["close_above_sma"] = close > sma_long
    out["close_gt_prev"] = close > prev_close
    return out


def generate_signals(df, ma_long, lookback_hi, pullback_atr, atr_n, hold_bars):
    close = df["close"]
    ind = indicators(df, ma_long, lookback_hi, pullback_atr, atr_n, hold_bars)

    valid = ind["sma_long"].notna() & ind["atr"].notna() & ind["rolling_high_prev"].notna()

    estructura_alcista = close > ind["sma_long"]
    retroceso_somero = close < ind["pullback_level"]
    recuperacion = close > close.shift(1)

    entries = valid & estructura_alcista & retroceso_somero & recuperacion
    entries = entries.fillna(False)

    ruptura_estructura = (close < ind["sma_long"]).fillna(False)

    n = len(df)
    exit_by_time = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exit_by_time.iloc[exit_positions] = True

    exits = (exit_by_time | ruptura_estructura).fillna(False)

    return entries, exits
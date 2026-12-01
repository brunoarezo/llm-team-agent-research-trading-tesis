import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_periodo": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, ma_periodo, hold_bars):
    close = df["close"]
    sma = close.rolling(window=ma_periodo, min_periods=ma_periodo).mean()
    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_vs_sma"] = close - sma
    out["dayofweek"] = dow
    out["is_valid_day"] = pd.Series(dow, index=df.index).isin([1, 2, 3])
    return out


def generate_signals(df, ma_periodo, hold_bars):
    close = df["close"]
    sma = close.rolling(window=ma_periodo, min_periods=ma_periodo).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    valid_day = dow.isin([1, 2, 3])
    above_ma = close > sma

    entries = valid_day & above_ma
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits
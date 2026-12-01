import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_mult": (1.2, 3.5, "float"),
    "atr_len": (10, 80, "int"),
    "close_pct": (0.1, 0.45, "float"),
    "ma_len": (20, 220, "int"),
    "hold_bars": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, range_mult, atr_len, close_pct, ma_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    # ATR calculado solo con barras anteriores (excluye la barra actual)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["midpoint"] = midpoint
    return out


def generate_signals(df, range_mult, atr_len, close_pct, ma_len, hold_bars):
    ind = indicators(df, range_mult, atr_len, close_pct, ma_len, hold_bars)
    close = df["close"]

    expansion = ind["range_ratio"] > range_mult
    low_close = ind["close_pos"] < close_pct
    below_ma = close < ind["ma"]

    setup = expansion & low_close & below_ma & ind["atr"].notna() & ind["ma"].notna() & ind["close_pos"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_midpoint = np.nan

    setup_arr = setup.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ind["ma"].to_numpy()
    midpoint_arr = ind["midpoint"].to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_mid = close_arr[i] > entry_midpoint
            cond_ma = close_arr[i] > ma_arr[i] if not math.isnan(ma_arr[i]) else False
            cond_time = bars_held >= hold_bars
            if cond_mid or cond_ma or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_midpoint = np.nan
            continue

        # Señal se evalua con la barra anterior ya cerrada (setup[i-1]),
        # y la entrada ocurre en la apertura de la barra actual i.
        if i > 0 and setup_arr[i - 1]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_midpoint = midpoint_arr[i - 1]

    return entries, exits
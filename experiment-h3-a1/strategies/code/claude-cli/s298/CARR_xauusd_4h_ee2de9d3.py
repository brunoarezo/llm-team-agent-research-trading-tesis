import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (8, 40, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "ma_len": (30, 150, "int"),
    "hold_max": (10, 60, "int"),
    "lookback_pct": (100, 400, "int"),
}


def indicators(df, n_rango, comp_pct, ma_len, hold_max, lookback_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_rango_i = int(n_rango)
    ma_len_i = int(ma_len)
    lookback_pct_i = int(lookback_pct)

    roll_high = high.rolling(n_rango_i).max()
    roll_low = low.rolling(n_rango_i).min()
    rango_n = roll_high - roll_low
    rango_rel = rango_n / close

    pct_rank = rango_rel.rolling(lookback_pct_i, min_periods=lookback_pct_i).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    ma = close.rolling(ma_len_i).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_n"] = rango_n
    out["rango_rel"] = rango_rel
    out["pct_rank"] = pct_rank
    out["ma"] = ma
    return out


def generate_signals(df, n_rango, comp_pct, ma_len, hold_max, lookback_pct):
    close = df["close"]
    ind = indicators(df, n_rango, comp_pct, ma_len, hold_max, lookback_pct)

    pct_rank = ind["pct_rank"]
    ma = ind["ma"]

    comp_threshold = comp_pct / 100.0

    close_prev = close.shift(1)

    compresion = pct_rank < comp_threshold
    tendencia_alcista = close > ma
    momentum_positivo = close > close_prev

    entries = (compresion & tendencia_alcista & momentum_positivo).fillna(False)

    below_ma = (close < ma).fillna(False)

    hold_max_i = int(hold_max)
    n = len(df)
    entries_arr = entries.to_numpy()
    below_ma_arr = below_ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    bars_since_entry = -1
    in_position = False
    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if below_ma_arr[i] or bars_since_entry >= hold_max_i:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = -1

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
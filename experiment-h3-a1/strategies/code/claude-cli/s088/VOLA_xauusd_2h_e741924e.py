import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 25, "int"),
    "atr_pct": (10.0, 40.0, "float"),
    "mult_exp": (1.2, 3.0, "float"),
    "n_look": (5, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def _atr(high, low, close, n):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean(), tr


def indicators(df, n_atr, atr_pct, mult_exp, n_look, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    atr, tr = _atr(high, low, close, n_atr)

    atr_rank_pct = atr.rolling(400, min_periods=50).rank(pct=True) * 100.0

    ma_atr = close.rolling(n_atr).mean()

    prev_bear = close < open_
    prev_tr_expansion = tr > (mult_exp * atr)

    rolling_min_prev = low.rolling(n_look).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rank_pct"] = atr_rank_pct
    out["ma_atr"] = ma_atr
    out["true_range"] = tr
    out["prev_bear"] = prev_bear.astype(float)
    out["prev_tr_expansion"] = prev_tr_expansion.astype(float)
    out["rolling_min_prev"] = rolling_min_prev
    return out


def generate_signals(df, n_atr, atr_pct, mult_exp, n_look, hold_max):
    close = df["close"]

    ind = indicators(df, n_atr, atr_pct, mult_exp, n_look, hold_max)

    contraction = ind["atr_rank_pct"].shift(1) < atr_pct
    pullback_bar = (ind["prev_bear"].shift(1) > 0.5) & (ind["prev_tr_expansion"].shift(1) > 0.5)
    below_range_low = close < ind["rolling_min_prev"]

    entries = contraction & pullback_bar & below_range_low
    entries = entries.fillna(False)

    exit_signal = close > ind["ma_atr"]
    exit_signal = exit_signal.fillna(False)

    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits
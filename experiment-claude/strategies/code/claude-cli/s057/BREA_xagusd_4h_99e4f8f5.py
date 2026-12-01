import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "pct_comp": (5.0, 40.0, "float"),
    "n_ruptura": (5, 40, "int"),
    "lookback_pct": (100, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_atr, pct_comp, n_ruptura, lookback_pct, hold_max):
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

    atr = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean()

    rank_pct = atr.rolling(window=int(lookback_pct), min_periods=int(lookback_pct)).rank(pct=True)

    in_compression = rank_pct <= (pct_comp / 100.0)

    rolling_high_prev = high.shift(1).rolling(window=int(n_ruptura), min_periods=int(n_ruptura)).max()
    rolling_low_prev = low.shift(1).rolling(window=int(n_ruptura), min_periods=int(n_ruptura)).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rank_pct"] = rank_pct
    out["in_compression"] = in_compression.astype(float)
    out["rolling_high_prev"] = rolling_high_prev
    out["rolling_low_prev"] = rolling_low_prev

    return out


def generate_signals(df, n_atr, pct_comp, n_ruptura, lookback_pct, hold_max):
    ind = indicators(df, n_atr, pct_comp, n_ruptura, lookback_pct, hold_max)

    close = df["close"]

    in_compression = ind["in_compression"] > 0.5
    breakout_up = close > ind["rolling_high_prev"]

    raw_entries = (in_compression & breakout_up).fillna(False)

    breakout_down = (close < ind["rolling_low_prev"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    raw_entries_arr = raw_entries.to_numpy()
    breakout_down_arr = breakout_down.to_numpy()

    hold_max_int = int(hold_max)

    for i in range(n):
        if not in_position:
            if raw_entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if breakout_down_arr[i] or bars_in_trade >= hold_max_int:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (20, 80, "int"),
    "n_atr": (5, 30, "int"),
    "comp_pct": (5.0, 50.0, "float"),
    "n_salida": (5, 50, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, n_donchian, n_atr, comp_pct, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_pct = atr / close
    atr_pct_prev = atr_pct.shift(1)

    comp_threshold = atr_pct_prev.rolling(window=300, min_periods=50).quantile(
        comp_pct / 100.0
    )

    donchian_upper = high.shift(1).rolling(window=n_donchian, min_periods=n_donchian).max()
    donchian_lower_exit = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["atr_pct_prev"] = atr_pct_prev
    out["comp_threshold"] = comp_threshold
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_exit"] = donchian_lower_exit
    return out


def generate_signals(df, n_donchian, n_atr, comp_pct, n_salida, hold_max):
    ind = indicators(df, n_donchian, n_atr, comp_pct, n_salida, hold_max)

    breakout = df["close"] > ind["donchian_upper"]
    compression_ok = ind["atr_pct_prev"] < ind["comp_threshold"]
    raw_entry = (breakout & compression_ok).fillna(False).to_numpy()

    channel_exit = (df["close"] < ind["donchian_lower_exit"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if channel_exit[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
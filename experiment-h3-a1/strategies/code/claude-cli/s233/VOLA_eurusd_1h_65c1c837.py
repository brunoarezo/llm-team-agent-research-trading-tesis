import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "ma_n": (10, 60, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "max_hold": (4, 48, "int"),
}


def indicators(df, atr_n, k_exp, ma_n, k_banda, max_hold):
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

    atr_avg = tr.rolling(atr_n).mean()

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    banda_inf = ma - k_banda * std

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_avg"] = atr_avg
    out["range_ratio"] = tr / atr_avg
    out["close_pos_in_range"] = close_pos
    out["ma"] = ma
    out["std"] = std
    out["banda_inf"] = banda_inf
    out["dist_to_banda"] = close - banda_inf
    return out


def generate_signals(df, atr_n, k_exp, ma_n, k_banda, max_hold):
    ind = indicators(df, atr_n, k_exp, ma_n, k_banda, max_hold)

    expansion = ind["range_ratio"] > k_exp
    cierre_agotado = ind["close_pos_in_range"] < (1.0 / 3.0)
    bajo_banda = df["close"] < ind["banda_inf"]

    entries = (expansion & cierre_agotado & bajo_banda).fillna(False)

    vuelve_a_media = df["close"] > ind["ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    vuelve_arr = vuelve_a_media.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if vuelve_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
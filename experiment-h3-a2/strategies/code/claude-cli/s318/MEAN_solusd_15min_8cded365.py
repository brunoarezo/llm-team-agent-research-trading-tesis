import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo": (20, 80, "int"),
    "k": (0.5, 4.0, "float"),
    "r": (1.1, 3.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, periodo, k, r, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(periodo).mean()

    log_ret = np.log(close / close.shift(1))
    std_log = log_ret.rolling(periodo).std()
    # desviación típica escalada por precio (nivel de precio de la propia barra)
    std_price = std_log * close

    lower_band = sma - k * std_price

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std_price"] = std_price
    out["lower_band"] = lower_band
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_ratio"] = tr / atr

    return out


def generate_signals(df, periodo, k, r, hold_max):
    ind = indicators(df, periodo, k, r, hold_max)
    close = df["close"]

    below_band = close < ind["lower_band"]
    range_spike = ind["true_range"] > r * ind["atr"]

    valid = ind["sma"].notna() & ind["lower_band"].notna() & ind["atr"].notna()

    entries = below_band & range_spike & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_val = ind["sma"].iloc[i]
            close_val = close.iloc[i]
            cross_up = pd.notna(sma_val) and close_val > sma_val
            time_out = bars_in_trade >= hold_max
            if cross_up or time_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_in_trade = 0

    return entries, exits
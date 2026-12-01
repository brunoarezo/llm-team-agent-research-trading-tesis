import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "ma_n": (10, 80, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, range_mult, ma_n, hold_max):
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

    # ATR calculado sobre las atr_n barras PREVIAS (shift(1)) para que la
    # propia barra de expansión no infle su propio umbral de comparación.
    atr = tr.rolling(atr_n).mean().shift(1)

    ma = close.rolling(ma_n).mean()
    range_ratio = tr / atr

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "range_ratio": range_ratio,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, ma_n, hold_max):
    ind = indicators(df, atr_n, range_mult, ma_n, hold_max)

    close = df["close"]
    open_ = df["open"]

    bearish = close < open_
    below_ma = close < ind["ma"]
    expansion = ind["true_range"] > (range_mult * ind["atr"])

    raw_entry = (expansion & bearish & below_ma).fillna(False)
    cross_exit = (close > ind["ma"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if bool(cross_exit.iloc[i]) or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_largo": (20, 100, "int"),
    "salida_n": (5, 40, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, sma_largo, salida_n, mult_vol, hold_max):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    donchian_high = high_prev.rolling(donchian_n).max()
    donchian_low_exit = low_prev.rolling(salida_n).min()
    sma_close = df["close"].rolling(sma_largo).mean()
    vol_sma20 = df["volume"].rolling(20).mean()
    vol_ratio = df["volume"] / vol_sma20

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "sma_close": sma_close,
            "vol_sma20": vol_sma20,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, sma_largo, salida_n, mult_vol, hold_max):
    ind = indicators(df, donchian_n, sma_largo, salida_n, mult_vol, hold_max)

    entry_cond = (
        (df["close"] > ind["donchian_high"])
        & (df["close"] > ind["sma_close"])
        & (df["volume"] > mult_vol * ind["vol_sma20"])
    ).fillna(False)

    exit_cond = (df["close"] < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_cond.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits
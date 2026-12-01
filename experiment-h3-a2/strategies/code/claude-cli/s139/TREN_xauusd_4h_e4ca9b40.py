import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 80, "int"),
    "n_salida": (5, 40, "int"),
    "tendencia_n": (10, 100, "int"),
    "atr_period": (7, 28, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, n_entrada, n_salida, tendencia_n, atr_period, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_upper = high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    donchian_lower = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()
    trend_ma = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    return pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower": donchian_lower,
            "trend_ma": trend_ma,
            "atr": atr,
        },
        index=df.index,
    )


def generate_signals(df, n_entrada, n_salida, tendencia_n, atr_period, atr_mult):
    ind = indicators(df, n_entrada, n_salida, tendencia_n, atr_period, atr_mult)
    close = df["close"]

    donchian_upper = ind["donchian_upper"]
    donchian_lower = ind["donchian_lower"]
    trend_ma = ind["trend_ma"]
    atr = ind["atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = -np.inf

    for i in range(len(df)):
        c = close.iloc[i]

        if not in_position:
            upper = donchian_upper.iloc[i]
            ma = trend_ma.iloc[i]
            if not pd.isna(upper) and not pd.isna(ma) and c > upper and c > ma:
                entries.iloc[i] = True
                in_position = True
                running_max = c
        else:
            if c > running_max:
                running_max = c

            lower = donchian_lower.iloc[i]
            atr_val = atr.iloc[i]

            channel_exit = (not pd.isna(lower)) and c < lower
            atr_exit = (not pd.isna(atr_val)) and c < (running_max - atr_mult * atr_val)

            if channel_exit or atr_exit:
                exits.iloc[i] = True
                in_position = False
                running_max = -np.inf

    return entries, exits
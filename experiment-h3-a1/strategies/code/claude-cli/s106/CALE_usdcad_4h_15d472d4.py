import pandas as pd

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hold_bars": (3, 18, "int"),
    "periodo_ma": (5, 30, "int"),
}


def indicators(df, dia_entrada, hold_bars, periodo_ma):
    close = df["close"]
    sma = close.rolling(window=periodo_ma, min_periods=periodo_ma).mean()
    dist_to_sma = close - sma

    day_of_week = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    is_first_bar_of_day = (day_of_week != day_of_week.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "dist_to_sma": dist_to_sma,
            "day_of_week": day_of_week,
            "is_first_bar_of_day": is_first_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hold_bars, periodo_ma):
    ind = indicators(df, dia_entrada, hold_bars, periodo_ma)

    day_match = ind["day_of_week"] == float(dia_entrada)
    first_bar = ind["is_first_bar_of_day"] == 1.0
    above_sma = df["close"] > ind["sma"]

    entries = (day_match & first_bar & above_sma).fillna(False).astype(bool)
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits
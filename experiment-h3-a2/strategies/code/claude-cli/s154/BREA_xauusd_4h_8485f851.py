import pandas as pd

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_tendencia": (50, 250, "int"),
    "n_salida": (5, 40, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_canal, n_tendencia, n_salida, hold_max):
    close = df["close"]

    breakout_level = close.shift(1).rolling(n_canal, min_periods=n_canal).max()
    ma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    salida_level = close.shift(1).rolling(n_salida, min_periods=n_salida).min()

    return pd.DataFrame(
        {
            "breakout_level": breakout_level,
            "ma_tendencia": ma_tendencia,
            "salida_level": salida_level,
        },
        index=df.index,
    )


def generate_signals(df, n_canal, n_tendencia, n_salida, hold_max):
    ind = indicators(df, n_canal, n_tendencia, n_salida, hold_max)
    close = df["close"]

    breakout_level = ind["breakout_level"]
    ma_tendencia = ind["ma_tendencia"]
    salida_level = ind["salida_level"]

    raw_entry_cond = (close > breakout_level) & (close > ma_tendencia)
    raw_exit_cond = (close < salida_level) | (close < ma_tendencia)

    valid = breakout_level.notna() & ma_tendencia.notna() & salida_level.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(len(df)):
        if not valid.iloc[i]:
            continue

        if in_position:
            bars_in_position += 1
            if raw_exit_cond.iloc[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_cond.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits
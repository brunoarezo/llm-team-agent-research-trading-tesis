import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "atr_period": (5, 30, "int"),
    "stop_atr": (1.0, 6.0, "float"),
}


def indicators(df, n_entrada, n_salida, atr_period, stop_atr):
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

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    donchian_upper = high.rolling(n_entrada, min_periods=n_entrada).max().shift(1)
    donchian_lower_exit = low.rolling(n_salida, min_periods=n_salida).min().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "donchian_upper": donchian_upper,
            "donchian_lower_exit": donchian_lower_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entrada, n_salida, atr_period, stop_atr):
    ind = indicators(df, n_entrada, n_salida, atr_period, stop_atr)
    close = df["close"]
    donchian_upper = ind["donchian_upper"]
    donchian_lower_exit = ind["donchian_lower_exit"]
    atr = ind["atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_since_entry = np.nan

    for i in range(len(df)):
        c = close.iloc[i]

        if in_position:
            if np.isnan(max_since_entry) or c > max_since_entry:
                max_since_entry = c

            a = atr.iloc[i]
            stop_level = max_since_entry - stop_atr * a if not np.isnan(a) else np.nan

            du = donchian_lower_exit.iloc[i]
            exit_channel = (not np.isnan(du)) and c < du
            exit_stop = (not np.isnan(stop_level)) and c < stop_level

            if exit_channel or exit_stop:
                exits.iloc[i] = True
                in_position = False
                max_since_entry = np.nan
                continue

        if not in_position:
            up = donchian_upper.iloc[i]
            cond_entry = (not np.isnan(up)) and c > up
            if cond_entry:
                entries.iloc[i] = True
                in_position = True
                max_since_entry = c

    return entries, exits
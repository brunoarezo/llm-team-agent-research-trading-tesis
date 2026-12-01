import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_n": (10, 60, "int"),        # ventana para media/desviación de retornos
    "bb_k": (1.0, 3.0, "float"),    # multiplicador de desviaciones para la banda inferior
    "ma_n": (50, 300, "int"),       # ventana de la media larga (filtro de tendencia de fondo)
    "hold_max": (5, 60, "int"),     # barras máximas en posición
    "range_win": (10, 40, "int"),   # ventana para detectar la barra de mayor rango reciente
}


def indicators(df, bb_n, bb_k, ma_n, hold_max, range_win):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    returns = close.pct_change()

    roll_mean = close.rolling(bb_n).mean()
    roll_std_ret = returns.rolling(bb_n).std()
    lower_band = roll_mean - bb_k * roll_std_ret * close

    ma_long = close.rolling(ma_n).mean()

    bar_range = high - low
    range_max = bar_range.rolling(range_win).max()

    out = pd.DataFrame(
        {
            "roll_mean": roll_mean,
            "roll_std_ret": roll_std_ret,
            "lower_band": lower_band,
            "ma_long": ma_long,
            "bar_range": bar_range,
            "range_max": range_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, bb_n, bb_k, ma_n, hold_max, range_win):
    ind = indicators(df, bb_n, bb_k, ma_n, hold_max, range_win)
    close = df["close"]

    cond_below_band = close < ind["lower_band"]
    cond_trend_ok = close > ind["ma_long"]
    cond_not_biggest_range = ind["bar_range"] < ind["range_max"]

    entries_raw = (cond_below_band & cond_trend_ok & cond_not_biggest_range).fillna(False)
    exit_cross = (close > ind["roll_mean"]).fillna(False)

    n = len(df)
    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    entries_raw_vals = entries_raw.values
    exit_cross_vals = exit_cross.values

    in_pos = False
    bars_in_pos = 0

    for i in range(n):
        if not in_pos:
            if entries_raw_vals[i]:
                entries_final[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_cross_vals[i] or bars_in_pos >= hold_max:
                exits_final[i] = True
                in_pos = False

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)

    return entries, exits
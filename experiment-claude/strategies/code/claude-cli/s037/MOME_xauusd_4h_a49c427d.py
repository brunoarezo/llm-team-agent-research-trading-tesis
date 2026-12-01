import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "n_filtro": (20, 120, "int"),
    "n_salida": (5, 40, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_break, n_filtro, n_salida, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(n_break).max()
    donchian_low_exit = close.shift(1).rolling(n_salida).min()
    ma_filtro = close.rolling(n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma_filtro"] = ma_filtro
    out["dist_ruptura"] = close - donchian_high
    out["dist_ma"] = close - ma_filtro
    return out


def generate_signals(df, n_break, n_filtro, n_salida, hold_max):
    close = df["close"]

    ind = indicators(df, n_break, n_filtro, n_salida, hold_max)
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    ma_filtro = ind["ma_filtro"]

    ruptura = close > donchian_high
    alineado = close > ma_filtro
    entries_raw = (ruptura & alineado).fillna(False)

    exit_trailing = (close < donchian_low_exit).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_arr = entries_raw.to_numpy()
    exit_trailing_arr = exit_trailing.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_trailing_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits
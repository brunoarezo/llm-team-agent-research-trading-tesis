import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "exit_n": (5, 20, "int"),
    "atr_n": (7, 28, "int"),
    "compress_lookback": (100, 300, "int"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, donchian_n, exit_n, atr_n, compress_lookback, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal Donchian superior/inferior, excluyendo la barra actual
    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()

    # ATR clásico (True Range suavizado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    atr_pct = atr / close
    # Mediana móvil (solo pasado) del ATR relativo, para detectar compresión previa
    atr_pct_median = atr_pct.rolling(compress_lookback).median()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "atr": atr,
            "atr_pct": atr_pct,
            "atr_pct_median": atr_pct_median,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, exit_n, atr_n, compress_lookback, max_hold):
    ind = indicators(
        df,
        donchian_n=donchian_n,
        exit_n=exit_n,
        atr_n=atr_n,
        compress_lookback=compress_lookback,
        max_hold=max_hold,
    )
    close = df["close"]

    breakout = close > ind["donchian_high"]
    compressed = ind["atr_pct"] < ind["atr_pct_median"]

    entries = (breakout & compressed).fillna(False)

    exit_signal = (close < ind["donchian_low_exit"]).fillna(False)

    # Salida forzada por tiempo máximo en posición, simulando el trailing
    # temporal sin usar información futura: se cuenta barra a barra desde
    # la última entrada válida.
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    n = len(df)
    exits_final = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= max_hold:
                exits_final[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_final, index=df.index)

    return entries, exits
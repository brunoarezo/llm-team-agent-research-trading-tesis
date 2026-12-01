import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 60, "int"),
    "squeeze_n": (5, 30, "int"),
    "squeeze_pct": (0.10, 0.60, "float"),
    "exit_n": (5, 40, "int"),
    "max_hold": (10, 80, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, break_n, squeeze_n, squeeze_pct, exit_n, max_hold):
    close = df["close"]

    # Máximo de las últimas break_n barras CERRADAS anteriores (excluye la barra actual)
    rolling_max_prev = df["high"].rolling(break_n, min_periods=break_n).max().shift(1)

    # Rango medio verdadero (ATR-like) de squeeze_n barras, evaluado una barra
    # antes de la señal para no usar la barra de ruptura en la medición de contracción
    atr_squeeze = _atr(df, squeeze_n).shift(1)

    # Percentil móvil (sobre 250 barras) del propio atr_squeeze, calculado con
    # información pasada únicamente (rolling normal, sin center)
    atr_pct_rank = atr_squeeze.rolling(250, min_periods=squeeze_n + 10).rank(pct=True)

    sma_exit = close.rolling(exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_prev"] = rolling_max_prev
    out["atr_squeeze"] = atr_squeeze
    out["atr_pct_rank"] = atr_pct_rank
    out["sma_exit"] = sma_exit
    out["close"] = close
    return out


def generate_signals(df, break_n, squeeze_n, squeeze_pct, exit_n, max_hold):
    ind = indicators(df, break_n, squeeze_n, squeeze_pct, exit_n, max_hold)

    breakout = df["close"] > ind["rolling_max_prev"]
    contracted = ind["atr_pct_rank"] <= squeeze_pct

    entries = (breakout & contracted).fillna(False)

    exit_by_ma = (df["close"] < ind["sma_exit"]).fillna(False)

    # Salida por tiempo máximo en posición: se cuenta barras desde cada entrada
    # usando solo información disponible en cada instante (sin mirar al futuro)
    n = len(df)
    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_by_ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_ma_arr[i] or bars_in_pos >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
            elif entries_arr[i]:
                # ya en posición, una nueva señal de entrada no reabre nada
                pass
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
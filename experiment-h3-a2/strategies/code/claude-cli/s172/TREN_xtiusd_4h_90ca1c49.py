import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),   # longitud del canal Donchian (ruptura de máximo)
    "trend_n": (20, 100, "int"),     # SMA lenta que define el régimen de tendencia
    "exit_n": (5, 30, "int"),        # SMA rápida usada como gatillo de salida
    "hold_max": (10, 120, "int"),    # nº máximo de barras (4h) que se mantiene la posición
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]

    # Canal Donchian: máximo de las `donchian_n` barras PREVIAS (se excluye la
    # barra en curso desplazando una posición hacia adelante).
    donchian_upper = high.rolling(donchian_n).max().shift(1)

    # Filtro de tendencia y media de salida, medidos con la barra ya cerrada.
    sma_trend = close.rolling(trend_n).mean()
    sma_exit = close.rolling(exit_n).mean()

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "sma_trend": sma_trend,
            "sma_exit": sma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    ind = indicators(df, donchian_n, trend_n, exit_n, hold_max)
    close = df["close"]

    donchian_upper = ind["donchian_upper"]
    sma_trend = ind["sma_trend"]
    sma_exit = ind["sma_exit"]

    # Ruptura: close cruza por encima del canal (no basta con estar por
    # encima, se exige el cruce respecto a la barra anterior).
    above_channel = close > donchian_upper
    prev_above = above_channel.shift(1).fillna(False)
    breakout = above_channel & (~prev_above)

    trend_ok = close > sma_trend
    raw_entry = (breakout & trend_ok).fillna(False)

    below_exit_sma = (close < sma_exit).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    below_exit_vals = below_exit_sma.to_numpy()

    in_position = False
    bars_in_trade = 0

    # Recorrido secuencial: la salida por tiempo (`hold_max`) depende de
    # cuántas barras han pasado desde la entrada, algo que no puede
    # expresarse de forma puramente vectorizada sin conocer el estado de
    # la posición barra a barra.
    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if below_exit_vals[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s